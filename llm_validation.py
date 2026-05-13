import json
import re
import urllib.request

from tqdm.auto import tqdm


def _extract_json(text):
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None

    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def evaluate_title(title, model="llama3.1", endpoint="http://localhost:11434/api/generate"):
    prompt = f"""
Оцени адекватность сгенерированного русскоязычного новостного заголовка по шкале от 1 до 5.

1 — бессмысленный набор слов.
2 — есть отдельные связные фрагменты, но заголовок в целом плохой.
3 — частично похож на заголовок, но заметно странный.
4 — выглядит как возможный заголовок, есть небольшая неестественность.
5 — выглядит как реалистичный новостной заголовок.

Верни только JSON в формате:
{{"score": число, "is_adequate": true или false, "reason": "короткое объяснение"}}

Заголовок: {title}
""".strip()

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0
        }
    }

    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=120) as response:
        data = json.loads(response.read().decode("utf-8"))

    raw_response = data.get("response", "")
    parsed = _extract_json(raw_response)

    if parsed is None:
        return {
            "title": title,
            "score": None,
            "is_adequate": None,
            "reason": raw_response.strip(),
        }

    return {
        "title": title,
        "score": parsed.get("score"),
        "is_adequate": parsed.get("is_adequate"),
        "reason": parsed.get("reason"),
    }


def evaluate_titles(titles, model="llama3.1", endpoint="http://localhost:11434/api/generate", desc=None):
    return [
        evaluate_title(title, model=model, endpoint=endpoint)
        for title in tqdm(titles, desc=desc)
    ]


def clean_generated_phrase(tokens):
    return " ".join(token for token in tokens if token not in {"<START>", "<END>"})
