from skill_client import SkillClient

with SkillClient() as client:
    ctx = client.create_context()["context_id"]
    r = client.execute_skill(
        "common.math.normalize_vector",
        {"vector": [3.0, 4.0, 0.0]},
        ctx,
    )
    print("status:", r["result"]["status"])
    print("outputs:", r["result"]["outputs"])
