# VoiceOps 2026: ZentroMart voice support agent

A customer-support agent for the fictional retailer ZentroMart. It answers from the company's policy documents, remembers the conversation, verifies callers, uses order and ticket tools, and speaks and listens through **Gnani speech-to-text and text-to-speech** (the only speech services used).

The project was built for the VoiceOps 2026 capstone. The organizers supply the dataset (policy documents, orders, practice questions and the mock tools). **The dataset is not in this repository.**

```text
audio -> Gnani STT -> [ analyze (LLM) -> identity/state (code) -> ESC rules (code) -> facts (code)
                        -> retrieve KB (hybrid) -> respond (LLM) -> guards (code) ] -> Gnani TTS -> audio
```

## What you need

| Requirement | Details |
|---|---|
| Python | Version not pinned. Use a recent 3.x release. |
| Gnani API key | Set `GNANI_API_KEY`. Needed for voice only. |
| One LLM key | Gemini through its OpenAI-compatible endpoint, or Anthropic. See `.env.example`. |
| Organizer dataset | `Capstone_Project_Dataset_FTTT_2026.zip`, extracted so that it holds `kb/`, `data/`, `tools/` and `practice/`. Needed for the agent, full test suite, and practice-data evaluation. The offline sample demo does not need it. |
| pytest | Installed with `requirements.txt`; needed to run the test suite. |

The dataset folder is listed in `.gitignore`. The code looks for it at `DATASET_DIR`, then inside the project folder, then next to the project folder, then in the current directory.

## Install

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env        # then fill GNANI_API_KEY and ONE LLM key. Never commit .env
# Extract Capstone_Project_Dataset_FTTT_2026.zip next to this folder (or set DATASET_DIR in .env)
python Capstone_Project_Dataset_FTTT_2026/validate_dataset.py
```

Optional, for better Hindi and Hinglish retrieval: `pip install sentence-transformers numpy`. Hybrid retrieval picks it up automatically.

`START_HERE.txt` is a short Windows PowerShell version of these steps.

## Run

### Offline sample demo

This small deterministic demo runs without API keys or the organizer dataset:

```bash
python demo.py
```

It reads [`examples/sample_refund.json`](examples/sample_refund.json) and computes the UPI refund window for a refund initiated on 12 October 2026. The sample includes the expected dates, so the script checks its result and exits with an error if they differ. With the bundled data, the window is 13–15 October (1/1 sample cases pass). There are no holidays in this example. It exercises the date calculation, not an LLM answer or a complete support call.

### Web UI

```bash
python app.py            # opens http://127.0.0.1:7860
```

Talk or type. Tap the mic, speak, and it stops by itself when you pause (tap again to stop early, Esc to cancel). The reply text appears as soon as the agent has it, and the voice follows a moment later. The **Case file** panel shows what the agent did for the selected reply:

- the order and identity-check state
- which policy sections it retrieved and used (click to read them)
- the tools it called
- how it understood a follow-up
- any handover ticket
- the time each step took

*Hands-free* starts listening again after each spoken reply. *Read aloud* also speaks replies to typed messages. The browser only records audio. All speech-to-text and text-to-speech goes through Gnani.

Options: `--host`, `--port`, `--no-browser`. The server binds to `127.0.0.1` by default and has **no authentication**. Use `--host 0.0.0.0` only on a network you trust. Microphones need `localhost` or https.

### Batch run (what the organizers use)

```bash
./run.sh <folder_of_audio> [out_folder]      # same as: python run.py --audio-dir <folder> --out out
```

On Windows, run the `python run.py` form directly. Add `--text-mode` to feed `.txt` files (one customer message per file) without calling Gnani.

For each file it saves `<n>.json` (transcript, reply text, spoken text, decision, tool calls, retrieved chunks and the ones used), `<n>.txt` and `<n>_reply.wav`, plus one `results.csv`. Files named `PC002_t1.wav`, `PC002_t2.wav` are played as one conversation. Any other name is an independent call. A bad file never stops the batch.

### Evaluate on the practice data

```bash
python evaluate.py step1 --no-cache # prompt-only LLM    -> "Step 1" score for the report
python evaluate.py step2            # RAG agent          -> "Step 2" score
python evaluate.py step2 --asr      # same, on asr_text (speech-like input)
python evaluate.py step3            # 23 conversations / 96 turns (tools, memory, handover)
```

Results are written to `eval_results/`, which is git-ignored. **This repository records no evaluation scores.** Run the commands with your own keys to get them.

### Tests

```bash
python -m pytest tests -q
```

The tests use a stub LLM, so they need no LLM or Gnani keys. Most tests need the organizer dataset; the sample demo above does not. They check the date and refund rules, text cleanup for speech, caching and conversation plumbing. They do not measure the quality of real LLM answers.

### Test and evaluation results

The sample demo passed its date check (1/1 cases). With pytest 9.1.1 and the organizer dataset supplied locally, `python -m pytest tests -q` passed: **36 passed**. After adding an explicit warranty-duration instruction, the latest uncached one-question RAG check passed (1/1, 100% evidence recall); Gemini returned two 503 errors before a retry succeeded. The full practice evaluation has not completed because Gemini has returned intermittent 503 errors and timeouts. The client now selects Gemini Flash-Lite when the Google OpenAI-compatible endpoint is configured and no model is specified. Rerun the evaluation commands when the endpoint is responding normally.

## How it works (and why)

- **Code does what must be exact.** Business-day refund ETAs, return deadlines, lateness, overdue-refund detection and the Assured-versus-marketplace rule are computed in `dates.py` and `facts.py` and handed to the LLM as facts. The LLM never does calendar arithmetic.
- **The identity check is a state machine** (`agent.py`): order ID, then `lookup_order(id)`, then ask for one of phone-last-4 or pincode, then verify. One retry is allowed, after which the caller is locked to policy help only. Order data is used only after `verified=True`. Verification values are redacted from history, logs and ticket summaries. Phone numbers never reach the LLM.
- **Escalation (ESC-1) is rule-based.** A ticket is created first, and the reply claims a handover only if the ticket was created. The triggers are:
  - the customer asks for a human
  - unauthorized order, payment or account activity
  - a legal threat
  - a product safety risk
  - a third or later contact about the same order within 7 days
  - a refund more than 3 business days past its maximum timeline
  - a damage, defect or wrong-item claim on an item priced above Rs 10,000
- **Return rules in code:** electronics have a 7-day window, or 10 days if delivered before 1 August 2026. Fashion orders placed 1 to 15 October 2026 get 30 days.
- **Grounding.** Section-level knowledge-base chunks keep their `[ID]`, status and `effective_from`. Precedence is policy, then guide, then help, then FAQ, then marketing. Superseded v3 return rules surface only for electronics delivered before 1 August 2026. FAQ lines shadowed by a policy are dropped. The responder may use only retrieved text and computed facts. Otherwise it says "I don't know" and offers a human.
- **Memory** holds the order, verification, last product or products, pending question (answered right after verification) and language.
- **Voice.** English speech uses `timbre-v2.5` with the voice `Kaveri` by default. Non-English replies use `timbre-v3.0` with the voice `Shivani`. Speech-to-text runs `en-IN` (English and Hinglish) and `hi-IN` in parallel. Long WAV files are split into clips of 55 seconds or less. Replies are rewritten for the ear (dates as "27th of October 2026", order IDs in groups of four, "49 rupees"). Gnani SDK 0.8.x rejects `hi-en` for TTS, so it falls back to `hi-IN`.
- **Guards** stop the agent from claiming cancellations, approvals or credits, from claiming a ticket without one, and make it disclose that it is an AI in the first reply.
- **LLM provider.** `LLM_PROVIDER` selects Anthropic or any OpenAI-compatible endpoint. Speed options (`LLM_CACHE`, `TTS_CACHE`, `PREWARM`, `STT_GRACE_S`, `LLM_ANALYZER_MODEL`) are described in `.env.example`.

## Web API

The UI talks to these endpoints. Chat and voice responses stream one JSON event per line.

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/chat` | POST | Send a typed message. |
| `/api/voice` | POST | Send recorded audio (multipart upload, up to 25 MB). |
| `/api/audio/<id>.wav` | GET | Fetch a synthesised reply. |
| `/api/reset` | POST | Start a new session. |
| `/api/config` | GET | Voice availability, LLM provider and model, TTS settings and example prompts. |

## Layout

```text
src/voiceops/     agent, kb, facts, dates, speech, llm, templates, prompts, server
web/index.html    browser UI
run.py            batch runner
evaluate.py       practice-data evaluation
demo.py           offline refund date example
app.py            web UI launcher
app_gradio.py     legacy demo (needs: pip install gradio)
tests/            unit and flow tests with a stub LLM
sample_outputs/   placeholder only; no generated outputs are committed
REPORT_TEMPLATE.md  outline for the written report
START_HERE.txt    short Windows quick start
```

## Known limits

- **Not verified against a live LLM or live Gnani in the build environment.** Run `evaluate.py` and a few recordings with your own keys.
- **Fixed reference date.** The agent treats today as 20 October 2026, the dataset's reference date, regardless of the real date.
- **Mock identity check.** The tools come from the organizers' dataset. The identity check is a simulation, not real authentication.
- **Language coverage.** Languages beyond English, Hindi and Hinglish rely on the LLM for scripted lines.
- **Dataset dependency.** The agent, practice-data evaluation, and most tests need the organizer dataset. `python demo.py` is a small offline example and does not need it.

## License

MIT. See [LICENSE](LICENSE). The license covers this repository's code only. It does not cover the organizer dataset, which is not included, or the Gnani SDK and service.
