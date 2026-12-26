INSTRUCTION = (
    "Answer the given question. You must conduct reasoning inside <think> and "
    "</think> first every time you get new information. After reasoning, if you "
    "find you lack some knowledge, you can call a search engine by <search> query "
    "</search> and it will return the top searched results between <information> "
    "and </information>. You can search as many times as your want. If you find no "
    "further external knowledge needed, you can directly provide the answer inside "
    "<answer> and </answer>, without detailed illustrations. For example, "
    "<answer> Beijing </answer>."
)


def build_prompt(question):
    return [
        {
            "role": "system",
            "content": "You are a helpful and harmless assistant.\n" + INSTRUCTION,
        },
        {"role": "user", "content": "Question: " + question},
    ]


def make_row(idx, qid, question, answers, data_source):
    answers = [
        a
        for a in dict.fromkeys(
            str(x) for x in answers if x is not None and str(x) != ""
        )
    ]
    return {
        "id": str(qid),
        "question": question,
        "golden_answers": answers,
        "data_source": data_source,
        "prompt": build_prompt(question),
        "ability": "fact-reasoning",
        "reward_model": {"ground_truth": {"target": answers}, "style": "rule"},
        "extra_info": {"index": idx, "split": "train"},
        "metadata": {"source": data_source},
    }
