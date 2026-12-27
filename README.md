# On-Device AI Document Q&A Assistant
PDF -> page text -> chunks -> local embeddings -> FAISS -> Qwen2.5 3B (Ollama) -> answer with page citations.

## Setup (MacBook Air M4, zsh)
Install Homebrew from https://brew.sh if needed. Then:
```zsh
brew install python@3.11
brew install --cask ollama
open -a Ollama
sleep 5
ollama pull qwen2.5:3b
cd ~/Downloads/local_ai_assistant    # where you unzipped it
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
The first run downloads the embedding model. After that it works offline.

## Test checklist
1. A 40+ page text PDF processes and shows its page count.
2. A factual question returns an answer whose cited page really contains it.
3. An unrelated question returns the "could not find" message.
4. Clear chat works; a non-text PDF shows an error.
5. With Wi-Fi off, it still answers.

## Evaluation
1. Put your PDF at `data/doc.pdf` and fill `evaluation/questions.csv` (page = PDF viewer page).
2. `python evaluation.py --pdf data/doc.pdf --chunk 180 --label before`
3. `python evaluation.py --pdf data/doc.pdf --chunk 320 --label after`
4. In both results files, grade Correct and Hallucination with Y or N. For unavailable questions, Correct = Y only if it declined.
5. `python metrics.py` creates `reports/evaluation_report.xlsx`, including the three worst failures (fewer if there are fewer). Check the suggested causes yourself.

## University ranking
Fill `university_research/universities.csv` using `SCORING_GUIDE.md`, then run `python university_research.py`.

## Limitations
No OCR; tables and multi-column layouts may extract poorly; chunks do not cross pages; page citations can be imperfect, so verify them.
RAM figures sum process memory and may under-count Apple GPU memory; compare with Activity Monitor.
