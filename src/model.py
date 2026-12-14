"""Answer generation with the Qwen3-0.6B language model."""

from transformers import AutoTokenizer, AutoModelForCausalLM


class AnswerGenerator:
    """Generate answers from a prompt holding context and question."""

    def __init__(self) -> None:
        """Load the tokenizer and the model."""
        self.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
        self.model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B")

    def genrate_answer(self, prompt: str) -> str | list[str]:
        # take prompt, convert it to chat template format
        # get input ids (using tokenizer)
        # feed them to model and generate output (ids)
        # decode ids and extract only the answer
        """Generate an answer for a prompt.

        Args:
            prompt: Retrieved context followed by the question.

        Returns:
            The decoded answer, without the prompt.
        """
        messages = [
            {
                "role": "system",
                "content": "you are an assistant, answer from context given,"
                " if the context ins't relevent or not enough say 'i don't "
                "know, context isn't relevent'"
            },
            {
                "role": "user",
                "content": prompt
            }
        ]

        # convert messages to string (this adds )
        chat_prompt = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False
        )

        input_tensor = self.tokenizer(
            chat_prompt,
            return_tensors="pt"
        )
        ouput_tensor = self.model.generate(**input_tensor, max_new_tokens=512)
        response = self.tokenizer.decode(
            ouput_tensor[0][input_tensor.input_ids.shape[1]:],
            skip_special_tokens=True)
        return response
