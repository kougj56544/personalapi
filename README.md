sudo apt-get update
sudo apt-get install -y git

mkdir -p /data/ai

git clone https://github.com/kougj56544/personalapi.git \
  /data/ai/personalapi

python3 /data/ai/personalapi/instabox_model_manager.py
