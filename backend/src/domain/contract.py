"""Input contract for 手工展台补位预测."""
from pydantic import BaseModel, ConfigDict, Field


SLUG = 'yangyang-craft-fair-probit'
TITLE = '手工展台补位预测'
METHOD = 'Probit 二元分类'
TEAM = '微桥手作周市的展商候补岗'
WORKFLOW = '候补名额按展商确认间隔和此前摆摊记录调整。全量电话确认容易占满开市前的排班，靠固定天数会漏掉尚未确认且需搬运的摊位。'
DOWNSTREAM = '把候补叫号概率、保留时段与需要人工核实的展台交接给排位岗。'
RESOURCE = 'maker-booth-history'
SAMPLE_FILE = 'craft-standby-s14.csv'
MIN_ROWS = 35


PRIMARY_OUTPUT = 'standby_probability'


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False, strict=True)
    id: str = Field(min_length=1, max_length=48, pattern=r"^[A-Za-z0-9._-]+$")
    confirmation_age_days: float = Field(ge=0, le=45)
    past_occupancy: float = Field(ge=0, le=1)
    unload_minutes: float = Field(ge=0, le=150)
    needs_standby: int = Field(ge=0, le=1)
    observed: int = Field(ge=0, le=1)


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    notify_probability: float = Field(0.5, ge=0.35, le=0.75)


def normalize(rows):
    identifiers = {row["id"] for row in rows}
    if len(identifiers) != len(rows):
        raise ValueError("Observation IDs must be unique within a batch.")
    return rows
