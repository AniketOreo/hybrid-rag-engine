"""Split the '---' front matter header from a Markdown document."""


def parse_front_matter(text: str) -> tuple[dict[str, str] | None, str]:
    """Split '---\\nkey: value\\n---\\nbody' into (meta, body).

    meta is None when the document has no front matter. Only flat 'key: value' lines are
    supported, which is all the knowledge base uses (so no YAML dependency is needed).
    """
    lines = text.lstrip("﻿").splitlines()
    if not lines or lines[0].strip() != "---":
        return None, text
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            meta = {}
            for line in lines[1:i]:
                if ":" in line:
                    key, value = line.split(":", 1)
                    meta[key.strip()] = value.strip()
            return meta, "\n".join(lines[i + 1:])
    return None, text
