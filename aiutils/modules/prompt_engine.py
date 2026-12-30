from pathlib import Path

from jinja2 import Template

from .diffs import Diffs


class PromptEngine:
    def __init__(self):
        self.prompt = ""
        self.filepath = ""
        self.kwargs = {}

    def set_prompt(self):
        self.prompt = (
            Path(self.filepath).read_text(encoding="utf-8").format(**self.kwargs)
        )

    def set_template_prompt(self, filepath="default"):

        if filepath == "default":
            self.filepath = (
                Path(__file__).resolve().parent.parent
                / "custom_templates/prompt_template.j2"
            )
        else:
            self.filepath = filepath

        self.prompt = Template(Path(self.filepath).read_text(encoding="utf-8")).render(
            kwargs=self.kwargs
        )

    def save_prompt(self, path):
        Path(path).write_text(self.prompt)


class Refactor:
    def __init__(self):
        self.prompt = ""
        self.kwargs = {}
        self.prompt_engine = PromptEngine()
        self.context_file_paths = []
        self.target_file_paths = []
        self.verbose = False

    def get_script(self, path):
        with open(path, "r") as f:
            return f.read()

    def undo_diffs(self):
        diffs = Diffs()
        diffs.undo_last_diffs()

    async def refactor_script(self):
        diffs = Diffs()
        print("Generating diff ...")
        await diffs.apply_diff(
            self.prompt_engine.prompt, self.target_file_paths, verbose=self.verbose
        )
