#!/usr/bin/env python3
"""Small interactive model manager for llama.app / llama.cpp on InstaBox."""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE_DIR = Path('/data/ai')
HF_HOME = BASE_DIR / 'cache'
HF_HUB_CACHE = HF_HOME / 'hub'
DEFAULT_PORT = 9931
PRESET_PORTS = [9931, 9932, 8000, 8080]
DEFAULT_CONTEXT = 4096

# Keep Hugging Face downloads on the persistent /data volume.
BASE_DIR.mkdir(parents=True, exist_ok=True)
HF_HOME.mkdir(parents=True, exist_ok=True)
HF_HUB_CACHE.mkdir(parents=True, exist_ok=True)
os.environ['HF_HOME'] = str(HF_HOME)
os.environ['HF_HUB_CACHE'] = str(HF_HUB_CACHE)
os.environ['LLAMA_CACHE'] = str(HF_HUB_CACHE)


def find_llama() -> str | None:
    found = shutil.which('llama')
    if found:
        return found
    fallback = Path.home() / '.llama-app' / 'llama'
    return str(fallback) if fallback.is_file() else None


LLAMA = find_llama()


def run_capture(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env=os.environ.copy(), check=False
    )


def cache_models() -> tuple[list[str], str]:
    """Use llama's own cache-list command; return parsed IDs and raw output."""
    result = run_capture([LLAMA, 'serve', '-cl'])
    raw = result.stdout or ''
    models: list[str] = []
    ansi = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
    for line in raw.splitlines():
        clean = ansi.sub('', line).strip()
        match = re.match(r'^\d+[.)]\s+(.+?)\s*$', clean)
        if match:
            item = match.group(1).strip()
            if '/' in item and item not in models:
                models.append(item)
    return models, raw


def print_cache() -> list[str]:
    print('\n========== DOWNLOADED MODELS ==========')
    models, raw = cache_models()
    if models:
        for i, model in enumerate(models, 1):
            print(f' {i}. {model}')
    else:
        print(raw.strip() or 'No cached models were reported by llama.')
        print('\nIf you have downloaded a model but it is missing here, check that it was downloaded using this manager\'s /data/ai/cache location.')
    print('=======================================\n')
    return models


def http_json(url: str, timeout: int = 20):
    request = urllib.request.Request(
        url,
        headers={'User-Agent': 'InstaBox-Llama-Model-Manager/1.0', 'Accept': 'application/json'},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode('utf-8'))


def parse_hf_input(value: str) -> tuple[str, str | None, str | None] | None:
    """Return (repo_id, quant, exact_gguf_filename) for HF URLs or repo IDs."""
    value = value.strip()
    if value.startswith(('https://', 'http://')):
        parsed = urllib.parse.urlparse(value)
        if parsed.hostname not in {'huggingface.co', 'www.huggingface.co', 'hf.co'}:
            return None
        parts = [urllib.parse.unquote(p) for p in parsed.path.strip('/').split('/') if p]
        if len(parts) < 2:
            return None
        repo = f'{parts[0]}/{parts[1]}'
        filename = None
        if len(parts) >= 4 and parts[2] in {'blob', 'resolve'}:
            # URL forms: /owner/repo/blob/main/path/file.gguf
            #            /owner/repo/resolve/main/path/file.gguf
            if len(parts) >= 5:
                filename = '/'.join(parts[4:])
        quant = None
        return repo, quant, filename

    match = re.fullmatch(r'([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)(?::([A-Za-z0-9_.-]+))?', value)
    if match:
        return match.group(1), match.group(2), None
    return None


def search_hf_gguf(query: str) -> list[dict]:
    params = urllib.parse.urlencode({
        'search': query, 'sort': 'downloads', 'direction': '-1', 'limit': '30', 'full': 'true'
    })
    data = http_json('https://huggingface.co/api/models?' + params)
    results = []
    for item in data if isinstance(data, list) else []:
        repo = item.get('id') or item.get('modelId')
        if not repo or '/' not in repo:
            continue
        files = [s.get('rfilename', '') for s in item.get('siblings', []) if isinstance(s, dict)]
        gguf_files = [name for name in files if name.lower().endswith('.gguf')]
        tags = item.get('tags') or []
        if gguf_files or 'gguf' in [str(t).lower() for t in tags] or 'gguf' in repo.lower():
            results.append({
                'id': repo,
                'downloads': item.get('downloads', 0),
                'likes': item.get('likes', 0),
                'files': gguf_files,
            })
    return results


def quant_choices(files: list[str]) -> list[str]:
    found = set()
    for name in files:
        stem = Path(name).stem
        for match in re.finditer(r'(?i)(?:^|[-_.])((?:IQ|Q)\d+(?:_[A-Z0-9]+)+)(?=$|[-_.])', stem):
            found.add(match.group(1).upper())
    preferred = ['Q4_K_M', 'Q4_K_S', 'Q4_0', 'Q5_K_M', 'Q5_K_S', 'Q5_0', 'Q6_K', 'Q8_0', 'IQ4_XS']
    return sorted(found, key=lambda q: (preferred.index(q) if q in preferred else len(preferred), q))


def inspect_hf_repo(repo: str) -> list[str] | None:
    """Return .gguf file list; None means the Hub lookup could not be completed."""
    url = 'https://huggingface.co/api/models/' + urllib.parse.quote(repo, safe='/') + '?blobs=true'
    try:
        info = http_json(url)
        siblings = info.get('siblings', []) if isinstance(info, dict) else []
        return [s.get('rfilename', '') for s in siblings
                if isinstance(s, dict) and s.get('rfilename', '').lower().endswith('.gguf')]
    except Exception:
        return None


def choose_model_to_download() -> tuple[str, str | None, str | None] | None:
    raw = input('Paste a Hugging Face model URL, owner/repo, or a model name to search: ').strip()
    if not raw:
        return None

    parsed = parse_hf_input(raw)
    if parsed:
        repo, quant, filename = parsed
    else:
        print('\nSearching Hugging Face for GGUF repositories...')
        try:
            results = search_hf_gguf(raw)
        except Exception as exc:
            print(f'Hugging Face search failed: {exc}')
            print('Try pasting the exact Hugging Face repository URL or owner/repo instead.')
            return None
        if not results:
            print('No matching GGUF repositories were found. llama.cpp needs a GGUF model.')
            print('Try an exact Hugging Face GGUF repository URL, for example: owner/model-GGUF')
            return None
        print('\nMatching GGUF repositories (sorted by downloads):')
        for i, item in enumerate(results[:10], 1):
            print(f" {i}. {item['id']}  | downloads: {item['downloads']:,}")
        selection = input('Choose a number (or Enter to cancel): ').strip()
        if not selection.isdigit() or not (1 <= int(selection) <= min(10, len(results))):
            print('Cancelled.')
            return None
        repo = results[int(selection) - 1]['id']
        quant = None
        filename = None

    if filename and not filename.lower().endswith('.gguf'):
        print('The selected file URL does not point to a .gguf file. Please use a GGUF file link.')
        return None

    files = [filename] if filename else inspect_hf_repo(repo)
    if not filename and files == []:
        print(f'\nThat repository does not appear to contain any .gguf files: {repo}')
        print('This manager only downloads GGUF models compatible with llama.cpp.')
        return None
    if not filename and files is None:
        answer = input('Could not verify repository files through the Hub API. Continue anyway? [y/N]: ').strip().lower()
        if answer != 'y':
            return None

    if filename:
        print(f'\nSelected repository: {repo}\nSelected GGUF file: {filename}')
    else:
        print(f'\nSelected repository: {repo}')
        if files:
            print('GGUF files found:')
            for name in files[:12]:
                print(' - ' + name)
            if len(files) > 12:
                print(f' ... and {len(files) - 12} more')
        if not quant:
            available_quants = quant_choices(files or [])
            if available_quants:
                print('Detected quantizations: ' + ', '.join(available_quants))
                default_quant = 'Q4_K_M' if 'Q4_K_M' in available_quants else available_quants[0]
                print(f'Default selected: {default_quant}')
                entered = input(f'Quantization [{default_quant}]: ').strip()
                quant = entered or default_quant
                if entered and available_quants and entered.upper() not in available_quants:
                    print('That quantization was not detected in this repository. Please choose one of: ' + ', '.join(available_quants))
                    return None
            else:
                quant = input('Quantization [Q4_K_M]: ').strip() or 'Q4_K_M'

    return repo, quant, filename


def download_model() -> None:
    selection = choose_model_to_download()
    if not selection:
        return
    repo, quant, filename = selection

    disk = shutil.disk_usage('/data')
    print(f'\nFree space on /data: {disk.free / (1024**3):.1f} GiB')
    print('Download location: ' + str(HF_HUB_CACHE))
    if disk.free < 2 * 1024**3:
        print('Warning: less than 2 GiB is free. Check the model size before continuing.')
        if input('Continue? [y/N]: ').strip().lower() != 'y':
            return

    if filename:
        hf_arg = repo
        detail = f'-hff {filename}'
    else:
        hf_arg = repo + (':' + quant if quant else '')
        detail = ''
    print(f'\nDownloading: {hf_arg} {detail}'.rstrip())
    print('This may take some time. Do not close the terminal during download.\n')

    # Prefer the download-only subcommand where this installed build supports it.
    help_result = run_capture([LLAMA, 'download', '--help'])
    if help_result.returncode == 0:
        command = [LLAMA, 'download', '-hf', hf_arg]
        if filename:
            command += ['-hff', filename]
    else:
        # Older builds can fetch and cache a model through a one-turn CLI run.
        command = [LLAMA, 'cli', '-hf', hf_arg]
        if filename:
            command += ['-hff', filename]
        command += ['-st', '-p', 'Reply with OK.', '-n', '1']

    try:
        result = subprocess.run(command, env=os.environ.copy(), check=False)
    except KeyboardInterrupt:
        print('\nDownload interrupted. Partial files may remain in the Hugging Face cache.')
        return
    if result.returncode == 0:
        print('\nDownload command completed.')
    else:
        print(f'\nDownload command exited with status {result.returncode}.')
    print_cache()


def choose_port() -> int | None:
    print('\nChoose a port:')
    for i, port in enumerate(PRESET_PORTS, 1):
        suffix = ' (llama default)' if port == DEFAULT_PORT else ''
        print(f' {i}. {port}{suffix}')
    print(' 5. Custom port')
    choice = input('Port option [1]: ').strip() or '1'
    if choice in {'1', '2', '3', '4'}:
        return PRESET_PORTS[int(choice) - 1]
    if choice == '5':
        raw = input('Enter custom port (1024-65535): ').strip()
        if raw.isdigit() and 1024 <= int(raw) <= 65535:
            return int(raw)
    print('Invalid port selection.')
    return None


def port_is_free(host: str, port: int) -> bool:
    check_host = '0.0.0.0' if host == '0.0.0.0' else '127.0.0.1'
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((check_host, port))
            return True
        except OSError:
            return False


def launch_model(model: str) -> None:
    print('\nContext size:')
    print(' 1. 4096 (recommended starting point)')
    print(' 2. 8192')
    print(' 3. 2048 (lower memory use)')
    print(' 4. Custom')
    ctx_choice = input('Context option [1]: ').strip() or '1'
    contexts = {'1': 4096, '2': 8192, '3': 2048}
    if ctx_choice in contexts:
        context = contexts[ctx_choice]
    elif ctx_choice == '4':
        value = input('Custom context size (tokens): ').strip()
        if not value.isdigit() or int(value) < 512:
            print('Invalid context size.')
            return
        context = int(value)
    else:
        print('Invalid context selection.')
        return

    port = choose_port()
    if port is None:
        return

    print('\nNetwork binding:')
    print(' 1. 127.0.0.1 — local only (safer default)')
    print(' 2. 0.0.0.0 — listen on all interfaces')
    host_choice = input('Binding option [1]: ').strip() or '1'
    if host_choice == '1':
        host = '127.0.0.1'
    elif host_choice == '2':
        host = '0.0.0.0'
        print('WARNING: all-interface binding can expose the chat/API. Use a firewall and authentication/reverse proxy.')
        if input('Continue with 0.0.0.0? [y/N]: ').strip().lower() != 'y':
            return
    else:
        print('Invalid binding selection.')
        return

    if not port_is_free(host, port):
        print(f'Port {port} is already in use. Stop the other server or choose another port.')
        return

    command = [LLAMA, 'serve', '-hf', model, '-c', str(context), '-np', '1',
               '--host', host, '--port', str(port)]
    print('\nStarting model: ' + model)
    print(f'Context: {context} | Port: {port} | Host: {host}')
    print(f'Web UI address inside the VPS: http://127.0.0.1:{port}')
    print('Press Ctrl+C to stop this model and return to the manager.\n')
    try:
        subprocess.run(command, env=os.environ.copy(), check=False)
    except KeyboardInterrupt:
        print('\nServer stopped. Returning to model manager.')


def main() -> int:
    global LLAMA
    if not LLAMA:
        print('Could not find the llama command.')
        print('Try: ~/.llama-app/llama --version')
        return 1

    print('===========================================')
    print('       INSTABOX LOCAL AI MODEL MANAGER')
    print('===========================================')
    print(f'llama executable: {LLAMA}')
    print(f'model cache:      {HF_HUB_CACHE}')

    while True:
        print('\nMain menu')
        print(' 1. List downloaded models')
        print(' 2. Select and launch a downloaded model')
        print(' 3. Download another GGUF model')
        print(' 4. Exit')
        choice = input('\nChoose an option [1-4]: ').strip()

        if choice == '1':
            print_cache()
        elif choice == '2':
            models = print_cache()
            if not models:
                manual = input('Enter exact cached model ID (or Enter to cancel): ').strip()
                if manual:
                    launch_model(manual)
                continue
            raw = input('Select model number: ').strip()
            if raw.isdigit() and 1 <= int(raw) <= len(models):
                launch_model(models[int(raw) - 1])
            else:
                print('Invalid model selection.')
        elif choice == '3':
            download_model()
        elif choice == '4':
            print('Goodbye.')
            return 0
        else:
            print('Please choose 1, 2, 3, or 4.')


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (EOFError, BrokenPipeError):
        print('\nExiting.')
        raise SystemExit(0)
