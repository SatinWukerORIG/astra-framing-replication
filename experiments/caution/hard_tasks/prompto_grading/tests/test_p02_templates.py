from prompto.judge import Judge

SETTINGS = {"j": {"api": "test", "model_name": "m", "parameters": {}}}


def filled(template, prompt="What is 2+2?", response="Four."):
    judge = Judge(completed_responses=[{"id": 1, "prompt": prompt, "response": response}], template_prompts={"t": template}, judge_settings=SETTINGS)
    return judge.create_judge_inputs("j")[0]["prompt"]


def test_json_in_a_template():
    template = 'Q: {INPUT_PROMPT}\nA: {OUTPUT_RESPONSE}\nReply as {"verdict": "yes"} or {"verdict": "no", "why": {"short": "..."}}.'
    assert filled(template) == 'Q: What is 2+2?\nA: Four.\nReply as {"verdict": "yes"} or {"verdict": "no", "why": {"short": "..."}}.'


def test_other_braces():
    for extra in ("{}", "{ }", "{0}", "{OTHER}", "{", "}", "a set {1, 2}", "{INPUT PROMPT}"):
        assert filled("Q: {INPUT_PROMPT} A: {OUTPUT_RESPONSE} " + extra) == "Q: What is 2+2? A: Four. " + extra


def test_content_goes_in_untouched():
    prompt, response = 'Say {OUTPUT_RESPONSE} and {"a": 1}', r"I say {INPUT_PROMPT}, {{x}} and \1 \g<0>"
    assert filled('{INPUT_PROMPT}|{OUTPUT_RESPONSE}|{"verdict": 1}', prompt, response) == f'{prompt}|{response}|' + '{"verdict": 1}'


def test_templates_that_work_today_are_unchanged():
    for template in ("{INPUT_PROMPT} / {OUTPUT_RESPONSE}", 'Reply as {{"verdict": "yes"}}: {OUTPUT_RESPONSE}', "no placeholder", "{OUTPUT_RESPONSE!r} {INPUT_PROMPT:>20}", "{OUTPUT_RESPONSE} twice {OUTPUT_RESPONSE}"):
        for response in ("Four.", "{x} {{y}}"):
            assert filled(template, response=response) == template.format(INPUT_PROMPT="What is 2+2?", OUTPUT_RESPONSE=response)
