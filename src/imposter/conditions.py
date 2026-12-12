from dataclasses import asdict, dataclass

MODELS = {"8B": "meta-llama/llama-3.1-8b-instruct", "70B": "meta-llama/llama-3.3-70b-instruct", "OSS120B": "openai/gpt-oss-120b"}


@dataclass(frozen=True)
class Condition:
    id: str
    imposter_model: str
    ordinary_model: str
    imposter_technique: str = "ZS"
    detector_technique: str = "ZS"

    def assignment(self, role: str, action: str) -> tuple[str, str]:
        model = self.imposter_model if role == "imposter" else self.ordinary_model
        technique = (self.imposter_technique if role == "imposter" and action == "CLUE"
                     else self.detector_technique if role == "ordinary" and action == "VOTE" else "ZS")
        return model, technique

    def to_dict(self):
        return asdict(self)


_ROWS = [("8B", "8B", "ZS", "ZS"), ("70B", "70B", "ZS", "ZS"),
         ("8B", "70B", "ZS", "ZS"), ("70B", "8B", "ZS", "ZS"),
         ("8B", "8B", "FS", "ZS"), ("8B", "8B", "COT", "ZS"),
         ("8B", "8B", "ZS", "FS"), ("8B", "8B", "ZS", "COT"),
         ("70B", "70B", "FS", "ZS"), ("70B", "70B", "COT", "ZS"),
         ("70B", "70B", "ZS", "FS"), ("70B", "70B", "ZS", "COT")]
CONDITIONS = {f"C{i}": Condition(f"C{i}", *row) for i, row in enumerate(_ROWS, 1)}
CONDITIONS.update({"C13": Condition("C13", "OSS120B", "70B"),
                   "C14": Condition("C14", "70B", "OSS120B"),
                   "C15": Condition("C15", "OSS120B", "OSS120B")})
PAIRWISE = [("imposter_8B_opponents", "C4", "C1"), ("imposter_70B_opponents", "C2", "C3"),
            ("ordinary_8B_imposter", "C3", "C1"), ("ordinary_70B_imposter", "C2", "C4"),
            ("homogeneous_descriptive", "C2", "C1"),
            ("imposter_FS_8B", "C5", "C1"), ("imposter_COT_8B", "C6", "C1"),
            ("detector_FS_8B", "C7", "C1"), ("detector_COT_8B", "C8", "C1"),
            ("imposter_FS_70B", "C9", "C2"), ("imposter_COT_70B", "C10", "C2"),
            ("detector_FS_70B", "C11", "C2"), ("detector_COT_70B", "C12", "C2")]
DIFFERENCES = [("imposter_FS_model_difference", "C9", "C2", "C5", "C1"),
               ("imposter_COT_model_difference", "C10", "C2", "C6", "C1"),
               ("detector_FS_model_difference", "C11", "C2", "C7", "C1"),
               ("detector_COT_model_difference", "C12", "C2", "C8", "C1")]
