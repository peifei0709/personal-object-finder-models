# Gemini dataset card

| Field | Value |
| --- | --- |
| Source | Visual Genome images and relationship annotations |
| Purpose | Detailed location guidance for household items |
| Train / validation / test | 100 / 22 / 31 |
| Input | Image with marked target and instruction |
| Label | Target, image region, relation, and visible landmark |
| Current tuning version | Detailed-guidance v2 |

Preparation normalizes spatial relationships, checks box geometry, marks the target, and separates image IDs across splits. V2 keeps the same image membership while expanding the expected answer. Approved manifests and JSONL are restored outside Git.

Crowdsourced relationships may be wrong or ambiguous. Automatic filtering is not full human verification. Marking the target simplifies the task compared with an unmarked camera scene. The small public benchmark does not establish real-world application accuracy. Keep image attribution and check redistribution terms.

Group photos support registration and scene evaluation. They are not included in the matching head's training set. See [data protocol](data-protocol.md).

