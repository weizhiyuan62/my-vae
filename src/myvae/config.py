from pydantic import BaseModel


class BaseConfig(BaseModel):
    def to_dict(self) -> dict:
        return self.model_dump(mode="json")


class AutoEncoderConfig(BaseConfig):
    input_dim | int = 28 * 28
    hidden_dim | int  = 256
    latent_dim | int = 64