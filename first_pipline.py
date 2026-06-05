from haystack import Pipeline
from haystack.components.builders import PromptBuilder

prompt_builder = PromptBuilder(
    template="Answer this question: {{question}}"
)

pipe = Pipeline()
pipe.add_component("prompt_builder", prompt_builder)

result = pipe.run(
    {
        "prompt_builder": {
            "question": "What is Ohm's law?"
        }
    }
)

print(result)