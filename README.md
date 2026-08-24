# Mac Local LLM Benchmark

這個小工具用來比較新舊 Mac 在本地 LLM 的實際表現。它支援：

- Ollama: `http://127.0.0.1:11434`
- LM Studio OpenAI-compatible server: `http://127.0.0.1:1234`
- oMLX OpenAI-compatible server: `http://127.0.0.1:8000`

它會量測：

- `ttft_s`: time to first token，互動體感最敏感
- `total_s`: 完整回覆耗時
- `wall_output_tok_s`: 從第一個 token 後開始算的輸出速度
- `output_tok_s`: provider 回報的 generation token/sec，目前 Ollama 較準
- `prompt_tok_s`: prompt processing token/sec，目前 Ollama 較準
- `load_s`: 模型載入時間，目前 Ollama 會回報
- `macos_version`: macOS 產品版本，例如 `26.5`
- `darwin_release` / `release`: Darwin kernel 版本，例如 `25.5.0`

## 快速開始

先確認服務已啟動。

Ollama:

```bash
ollama list
python3 llm_bench.py --provider ollama --model qwen3.5:35b-a3b-coding-nvfp4 --runs 5 --warmup 1 --label m5-max-128gb
```

LM Studio:

1. 打開 LM Studio
2. 載入模型
3. 開啟 Local Server
4. 使用畫面上顯示的 model id

```bash
python3 llm_bench.py --provider lmstudio --model local-model --runs 3 --warmup 1 --label old-mac
```

如果 LM Studio 不是跑在預設 port：

```bash
python3 llm_bench.py --provider lmstudio --model local-model --base-url http://127.0.0.1:1234
```

oMLX:

```bash
omlx serve --model-dir ~/models
export OMLX_API_KEY=<your-omlx-api-key>
curl -H "Authorization: Bearer $OMLX_API_KEY" http://127.0.0.1:8000/v1/models
python3 llm_bench.py --provider omlx --model MODEL_ID_FROM_OMLX --runs 5 --warmup 1 --label m5-max-128gb
```

如果 oMLX 顯示的是特定 model id，就把 `MODEL_ID_FROM_OMLX` 換成該名稱。`--base-url` 應填不含 `/v1` 的 root URL，例如 `http://127.0.0.1:8000`。`llm_bench.py` 預設會讀 `OMLX_API_KEY` 或 `OPENAI_API_KEY`，也可以用 `--api-key` 明確傳入；API key 不會寫進 result CSV/JSONL。

## 兩台 Mac 比較方式

在新舊 Mac 都用同一份 repo、同一個模型、同一個 quantization、同一個 prompt config。

舊 Mac:

```bash
python3 llm_bench.py --provider ollama --model qwen3.5:35b-a3b-coding-nvfp4 --runs 5 --warmup 1 --label old-mac
```

新 Mac:

```bash
python3 llm_bench.py --provider ollama --model qwen3.5:35b-a3b-coding-nvfp4 --runs 5 --warmup 1 --label new-mac
```

結果會輸出到 `results/`：

- `*.csv`: 每次 measured run，適合 commit 到 GitHub
- `*-summary.csv`: mean / median / p90，適合 commit 到 GitHub
- `*.jsonl`: 完整原始結果，預設被 `.gitignore` 忽略

CSV 裡的 `release` 是 Darwin kernel release，不是 macOS 產品版本。新產生的結果會另外包含 `macos_version`，比較適合在 blog 或表格裡稱作 macOS 版本。

比較兩台機器：

```bash
python3 compare_results.py --old results/OLD-summary.csv --new results/NEW-summary.csv
```

`speedup` 的意思是新 Mac 相對舊 Mac 的改善倍率。對 latency 指標例如 `ttft_s`、`total_s`，工具會自動用「舊耗時 / 新耗時」計算，所以越大越好；對 tok/s 指標則用「新速度 / 舊速度」。

## GitHub 同步方式

這個 repo 適合用 GitHub 在多台 Mac 之間同步 benchmark code 和整理後的結果。

建議 workflow：

```bash
git clone <repo-url>
cd aibenchmark
ollama pull qwen3.5:35b-a3b-coding-nvfp4
python3 llm_bench.py --provider ollama --model qwen3.5:35b-a3b-coding-nvfp4 --runs 5 --warmup 1 --label m1-max-64gb
git add README.md bench_config.json llm_bench.py compare_results.py results/**/*.csv
git commit -m "Add m1 max benchmark results"
git push
```

`results/**/*.jsonl` 會被忽略，因為它包含 provider raw metrics 和很長的 token context，通常不需要用來做跨機器比較。分析新舊 Mac 差異時，`*.csv` 和 `*-summary.csv` 已經足夠。

## 建議測試矩陣

至少測這幾種，會比較像真實使用：

- 高速 MoE：`qwen3.5:35b-a3b-coding-nvfp4`
- 高階 dense / multimodal：`qwen3.6:35b`
- 泛用高速 multimodal：`gemma4:26b`
- Coding baseline：`qwen3-coder:30b`
- Reasoning baseline：`gpt-oss:20b`
- 同模型不同 quant：例如 Q4_K_M、Q5_K_M、Q8_0、NVFP4
- 短 prompt 與長 prompt 分開看，因為 prompt processing 和 generation 受硬體影響不同

## 讓數字公平一點

- 兩台機器都接電源，關閉 Low Power Mode
- 先重開 Ollama 或 LM Studio，再跑一次冷啟動
- 冷啟動與熱啟動分開記錄
- 不要同時跑 Spotlight indexing、Docker build、影片轉檔
- 同一模型檔案、同一 context length、同一 temperature
- 每組至少 `--runs 5`，看 median，不要只看單次

## 已知注意事項

- 這是 local wall-clock benchmark，不是模型品質 benchmark。
- 不同模型的 tok/s 不能直接代表能力；大模型、MoE、vision model 的品質和速度 tradeoff 不同。
- Ollama 的 `output_tok_s` / `prompt_tok_s` 來自 provider 回報，通常比 LM Studio 的估算 token 數更準。
- LM Studio / oMLX 走 OpenAI-compatible streaming，目前 `output_tokens` 是用文字長度近似估算；跨機器比較同一 provider/model/prompt 仍有參考價值，但不要和 Ollama 的 provider token metrics 直接混為一談。
- 某些 Gemma 4 模型在目前 Ollama 串流路徑下可能出現 `output_chars=0`、`ttft_s` 空白，但仍有 provider 回報的 token 數與 eval duration。遇到這種情況，tok/s 可作吞吐參考，但 TTFT/可見輸出不應解讀。
- Vision model 可以用這套 script 測純文字 throughput，但不能代表圖片理解速度或 OCR 品質。

## 其它可考慮的工具

- `llama-bench`: llama.cpp 內建 benchmark，最適合量純推理核心，不經 Ollama/LM Studio server
- `MLX LM`: Apple Silicon 上常見的 MLX stack，可測 MLX-native 模型
- `hyperfine`: 對 CLI 啟動時間做穩定比較
- Activity Monitor / `powermetrics`: 看記憶體壓力、功耗、thermal throttling

這個 repo 的 `llm_bench.py` 比較偏「你實際透過 Ollama/LM Studio 使用時有多快」；`llama-bench` 比較偏「底層 inference engine 有多快」。兩個都跑，結論會最完整。
