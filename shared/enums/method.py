from enum import StrEnum


class Method(StrEnum):
    SOFTMAX = "softmax"
    TEMPERATURE = "temperature"
    MC_DROPOUT = "mc_dropout"

    @property
    def title(self):
        return METHOD_TITLES[self]


METHOD_TITLES = {
    Method.SOFTMAX: "Softmax",
    Method.MC_DROPOUT: "MC Dropout",
    Method.TEMPERATURE: "Temperature scaling",
}
