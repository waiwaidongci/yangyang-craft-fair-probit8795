"""Handoff criterion for 手工展台补位预测."""


RULE = {"metric": 'holdout_auc', "operator": '>=', "threshold": 0.81,
        "success_action": 'notify_craft_fair_standby', "fallback_action": 'check_booth_confirmation'}


def handoff(result):
    value = result["metrics"][RULE["metric"]]
    eligible = value >= RULE["threshold"]
    return {
        **RULE, "observed": value, "eligible": eligible,
        "action": RULE["success_action"] if eligible else RULE["fallback_action"],
        "review_ids": [row["id"] for row in result["records"] if row["review"]],
    }
