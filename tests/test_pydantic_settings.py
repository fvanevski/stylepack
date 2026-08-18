import os
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict
from pydantic import Field, BaseModel

class AnalysisConfig(BaseModel):
    base_url: str = "http://localhost"
    model: str = "fast"

class StylePackConfig(BaseSettings):
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)

    model_config = SettingsConfigDict(
        env_prefix="STYLEPACK_",
        env_nested_delimiter="__",
        env_file=".env",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (env_settings, dotenv_settings, init_settings, file_secret_settings)

os.environ["STYLEPACK_ANALYSIS__MODEL"] = "env-model"
c = StylePackConfig(analysis={"base_url": "yaml-url", "model": "yaml-model"})
print(c.analysis.base_url)
print(c.analysis.model)
