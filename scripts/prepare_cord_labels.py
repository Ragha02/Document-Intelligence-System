from datasets import load_dataset


def main() -> None:
    dataset = load_dataset("naver-clova-ix/cord-v2", split="train[:50]")
    field_counts: dict[str, int] = {}

    for row in dataset:
        ground_truth = row.get("ground_truth")
        if not ground_truth:
            continue

        if isinstance(ground_truth, str):
            import json

            ground_truth = json.loads(ground_truth)

        valid_line = ground_truth.get("valid_line", [])
        for group in valid_line:
            category = group.get("category")
            if category:
                field_counts[category] = field_counts.get(category, 0) + 1

    for field_name, count in sorted(field_counts.items(), key=lambda item: (-item[1], item[0])):
        print(f"{field_name}\t{count}")


if __name__ == "__main__":
    main()
