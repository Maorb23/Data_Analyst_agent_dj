# Dataset Setup

Place the Bitext Customer Service dataset here as `bitext.csv`, or pass another path with `--data-path`.

The file must include these columns:

- `flags`
- `instruction`
- `category`
- `intent`
- `response`

Example:

```bash
python main.py --data-path data/bitext.csv --session test_session --user-id test_user
```
