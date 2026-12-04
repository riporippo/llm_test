import requests
import sys

BASE_URL = "https://127.0.0.1:8080/"

def health_check():
	res = requests.get(BASE_URL + "health")
	if res.status_code == 200:
		return True
	else:
		return False

def chat(model_name, prompt):
	url = f"{BASE_URL}v1/chat/completions"
	headers = {"Content-Type": "application/json"}
	data = {
		"model": model_name,
		"messages": [
			{
				"role": "system",
				"content": "you are log analyser. you will be given a auditd log and you will analyse it and give a summary of the log in a few sentences."
			},
			{
				"role": "user",
				"content": "This is the auditd log: " + prompt
			}
		],
		"temperature": 0.7,
		"stream": False
	}
	res = requests.post(url, headers=headers, json=data)
	if res.status_code == 200:
		content = res.json()["choices"][0]["message"]["content"]
		# prompt_n: 入力プロンプトのトークン数
		# prompt_ms: 入力プロンプトの読み込み時間
		# prompt_per_token_ms: 1トークン当たりの入力プロンプトの読み込み時間
		# prompt_n: 出力プロンプトのトークン数
		# predicted_ms: 出力プロンプトの生成時間
		# predicted_per_token_ms: 1トークン当たりの出力プロンプトの生成時間
		prompt_n = res.json()["timings"]["prompt_n"]
		prompt_ms = res.json()["timings"]["prompt_ms"]
		prompt_per_token_ms = res.json()["timings"]["prompt_per_token_ms"]
		predicted_n = res.json()["timings"]["predicted_n"]
		predicted_ms = res.json()["timings"]["predicted_ms"]
		predicted_per_token_ms = res.json()["timings"]["predicted_per_token_ms"]
		return content, prompt_n, prompt_ms, prompt_per_token_ms, predicted_n, predicted_ms, predicted_per_token_ms
	else:
		print(f"Error: {res.status_code} - {res.text}")
		return None, None, None, None, None, None, None


def main():
	print("Starting benchmark...")
	print("Health Check")
	if health_check():
		print("Health check passed")
	else:
		print("Health check failed")
		sys.exit(1)
	

if "__main__" == __name__:
	main()