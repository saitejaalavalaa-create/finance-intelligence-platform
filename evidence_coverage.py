
def balance_evidence(
    selected_ids,
    evidence_registry,
    max_items=6
):

    # Step 1: Group evidence by research topic

    topic_groups = {}

    for citation_id, evidence in evidence_registry.items():

        topic = evidence["topic"]

        if topic not in topic_groups:

            topic_groups[topic] = []

        topic_groups[topic].append(citation_id)

    if len(topic_groups) > max_items:

        raise ValueError(
            "Evidence limit is smaller than topic count."
        )

    # Step 2: Filter invalid and duplicate IDs

    valid_selected_ids = []

    for citation_id in selected_ids:

        if not isinstance(citation_id, str):
            continue

        if citation_id not in evidence_registry:
            continue

        if citation_id in valid_selected_ids:
            continue

        valid_selected_ids.append(citation_id)

    # Step 3: Select one item from every topic

    balanced_ids = []

    for topic, available_ids in topic_groups.items():

        preferred_ids = [

            citation_id

            for citation_id in valid_selected_ids

            if citation_id in available_ids
        ]

        if preferred_ids:

            balanced_ids.append(preferred_ids[0])

        else:

            balanced_ids.append(available_ids[0])

    # Step 4: Fill remaining slots

    for citation_id in valid_selected_ids:

        if len(balanced_ids) >= max_items:
            break

        if citation_id not in balanced_ids:

            balanced_ids.append(citation_id)

    # Step 5: Report topic coverage

    covered_topics = {

        evidence_registry[citation_id]["topic"]

        for citation_id in balanced_ids
    }

    print("\n--- Evidence Coverage ---")

    print("Available topics:", len(topic_groups))

    print("Covered topics:", len(covered_topics))

    print("Balanced evidence IDs:", balanced_ids)

    return balanced_ids
