"""
load_and_chunk.py  -  Project 2, step 1 of the offline index pipeline.

Loads the FastAPI documentation (markdown), keeps metadata for every piece,
splits it into chunks on section boundaries, and writes one JSON object per
chunk.

WHY SECTION-AWARE CHUNKING
A naive chunker cuts every N characters and regularly slices a sentence,
a table or a code block in half. The docs already carry their own structure
as markdown headings, so we cut on headings first and only fall back to
splitting when a single section is too long. Code fences are never split.

CITATIONS
Every chunk records the public URL of the section it came from, for example
    docs/en/docs/tutorial/query-params.md  +  "## Defaults { #defaults }"
    -> https://fastapi.tiangolo.com/tutorial/query-params/#defaults
That URL is what the answer cites, so a citation can be clicked and checked.

HOW TO RUN (from Project_2)
    python index/load_and_chunk.py --size 800
    python index/load_and_chunk.py --size 400
    python index/load_and_chunk.py --size 1600

The brief requires chunk size and overlap to be tested rather than assumed,
so run it at several sizes and compare. Each run writes its own file, e.g.
data/processed/chunks_800.jsonl.

WHAT WE ACTUALLY COMPARED, AND WHAT WE DID NOT
We built 400, 800 and 1600 and chose 800 on chunk statistics and by reading
samples from each: 400 fragmented explanations across chunks, 1600 bundled
unrelated sections together. We did NOT measure recall at 400 and 1600,
because every evaluation question is bound to a chunk id and re-chunking
invalidates the whole set. Doing it properly needs a chunk-independent gold
standard - gold URLs rather than gold chunk ids. That gap is recorded in
design.md and postmortem.md rather than glossed over.
"""

import argparse
import json
import os
import re

DOCS_ROOT = "data/fastapi/docs/en/docs"
OUTPUT_DIR = "data/processed"
BASE_URL = "https://fastapi.tiangolo.com"

# Folders holding assets rather than prose, and pages that are link lists,
# changelogs or generated credits. None of them contain answerable content,
# and release-notes.md alone would swamp the index with thousands of
# near-identical entries.
SKIP_DIRS = {"css", "js", "img"}
SKIP_FILES = {
    "release-notes.md",
    "fastapi-people.md",
    "external-links.md",
    "newsletter.md",
    "translations.md",
    "translation-banner.md",
    "_llm-test.md",
    "management.md",
    "management-tasks.md",
}

# "## Some heading { #some-anchor }"  ->  level, text, anchor
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)(?:\s*\{\s*#([A-Za-z0-9_-]+)\s*\})?\s*$")
# FastAPI includes code samples with  {* ../../docs_src/x/tutorial001.py *}
INCLUDE_RE = re.compile(r"\{\*.*?\*\}")
CODE_FENCE_RE = re.compile(r"^\s*```")

# These docs embed raw HTML inside markdown: a logo, badge images, centred
# taglines, <style> blocks. Left in, that markup dominates a chunk's
# embedding - the front page produced one chunk of pure badge HTML and
# diluted the chunk holding FastAPI's own definition to about a third
# signal, so "what is FastAPI" retrieved nothing that defines it.
STYLE_SCRIPT_RE = re.compile(r"<(style|script)\b.*?</\1>", re.S | re.I)
# <dfn title="also known as autocompletion">Completion</dfn> carries meaning
# in the attribute, so keep both parts rather than dropping the explanation.
TITLED_TAG_RE = re.compile(
    r'<(?:dfn|abbr)[^>]*title="([^"]*)"[^>]*>(.*?)</(?:dfn|abbr)>', re.S | re.I)
HTML_TAG_RE = re.compile(r"<[^>]+>")
CODE_BLOCK_SPLIT_RE = re.compile(r"(```.*?```)", re.S)


def strip_html(text):
    """
    Remove HTML markup but keep the words inside it.

    Fenced code blocks are left untouched: a code sample may legitimately
    contain angle brackets, and stripping them would corrupt the code the
    chunk is meant to show.
    """
    parts = CODE_BLOCK_SPLIT_RE.split(text)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1:          # inside a fence - leave exactly as written
            out.append(part)
            continue
        part = STYLE_SCRIPT_RE.sub(" ", part)
        part = TITLED_TAG_RE.sub(r"\2 (\1)", part)
        part = HTML_TAG_RE.sub(" ", part)
        out.append(part)
    return "".join(out)


def slugify(text):
    """Fall back to a GitHub-style anchor when a heading has no explicit one."""
    text = text.lower()
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"[\s_]+", "-", text).strip("-")


def doc_url(rel_path):
    """docs/en/docs path -> public URL, mirroring how MkDocs publishes it."""
    path = rel_path.replace(os.sep, "/")
    if path.endswith("/index.md"):
        path = path[: -len("index.md")]
    elif path == "index.md":
        path = ""
    elif path.endswith(".md"):
        path = path[: -len(".md")] + "/"
    return f"{BASE_URL}/{path}"


def iter_markdown_files(root):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in sorted(filenames):
            if name.endswith(".md") and name not in SKIP_FILES:
                yield os.path.join(dirpath, name)


def strip_front_matter(lines):
    """Remove a leading YAML block if the file has one."""
    if lines and lines[0].strip() == "---":
        for i in range(1, len(lines)):
            if lines[i].strip() == "---":
                return lines[i + 1:]
    return lines


def split_into_sections(text):
    """
    Split a markdown document into sections at headings.

    Returns a list of dicts: title (the heading text), anchor, level, and
    body (the lines beneath it, up to the next heading of any level).
    Headings inside fenced code blocks are ignored, because a '# comment'
    in a Python sample is not a section.
    """
    lines = strip_front_matter(text.split("\n"))

    sections = []
    current = {"title": None, "anchor": None, "level": 0, "body": []}
    in_code = False

    for line in lines:
        if CODE_FENCE_RE.match(line):
            in_code = not in_code
            current["body"].append(line)
            continue

        match = None if in_code else HEADING_RE.match(line)
        if match:
            # Close the previous section before starting the new one.
            if current["title"] is not None or "".join(current["body"]).strip():
                sections.append(current)
            hashes, title, anchor = match.groups()
            current = {
                "title": title.strip(),
                "anchor": anchor or slugify(title),
                "level": len(hashes),
                "body": [],
            }
        else:
            current["body"].append(line)

    if current["title"] is not None or "".join(current["body"]).strip():
        sections.append(current)

    return sections


def clean_body(body_lines):
    """Drop include directives and HTML markup, collapse blank lines."""
    text = "\n".join(body_lines)
    text = INCLUDE_RE.sub("", text)
    text = strip_html(text)
    # Stripping tags leaves ragged spacing behind.
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"\n[ \t]+\n", "\n\n", text)
    return text.strip()


def split_long_text(text, max_chars, overlap):
    """
    Split one over-long section into pieces of at most max_chars.

    Splits on blank lines so paragraphs stay whole, and never inside a
    fenced code block: an opening ``` keeps the block attached to its
    piece even if that piece ends up over the limit. A truncated code
    sample is worse than a slightly long chunk.

    A piece is only emitted once it has reached min_piece characters.
    Without that rule a short lead-in line followed by a long list - very
    common in these docs - would be cut loose as its own chunk, e.g.
    "In summary, to apply partial updates you would:" with the actual
    steps in the next chunk. Such a fragment matches nothing useful and
    pollutes retrieval.
    """
    min_piece = max(150, max_chars // 3)
    blocks = text.split("\n\n")
    pieces, current, in_code = [], [], False

    for block in blocks:
        fences = block.count("```")
        current_text = "\n\n".join(current)
        candidate = "\n\n".join(current + [block])

        too_long = len(candidate) > max_chars
        worth_flushing = len(current_text) >= min_piece

        if current and too_long and worth_flushing and not in_code:
            pieces.append(current_text)
            # Carry the tail of the previous piece forward as overlap, so a
            # sentence spanning the boundary is still retrievable. Snap the
            # cut to a word boundary: slicing by raw character count left
            # chunks starting mid-word ("gh-performance)"), which embeds
            # badly and reads as corrupt to anyone inspecting a citation.
            if overlap > 0:
                tail = current_text[-overlap:]
                space = tail.find(" ")
                if 0 <= space < 40:
                    tail = tail[space + 1:]
                current = [tail, block]
            else:
                current = [block]
        else:
            current.append(block)

        if fences % 2 == 1:
            in_code = not in_code

    if current:
        pieces.append("\n\n".join(current))

    return [p.strip() for p in pieces if p.strip()]


def build_chunks(size, overlap):
    if not os.path.isdir(DOCS_ROOT):
        print(f"ERROR: {DOCS_ROOT} not found.")
        print("Clone the docs first:")
        print("  git clone --depth 1 --filter=blob:none --sparse "
              "https://github.com/fastapi/fastapi.git data/fastapi")
        print("  cd data/fastapi && git sparse-checkout set docs/en/docs")
        return None

    chunks = []
    files_read = 0

    for path in iter_markdown_files(DOCS_ROOT):
        rel_path = os.path.relpath(path, DOCS_ROOT)
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()

        sections = split_into_sections(text)
        if not sections:
            continue
        files_read += 1

        # The first level-1 heading is the document title; sections inherit it.
        doc_title = next((s["title"] for s in sections if s["level"] == 1), rel_path)
        # Top-level folder is a useful metadata filter: tutorial, advanced,
        # deployment, how-to, learn, reference, about.
        section_group = rel_path.replace(os.sep, "/").split("/")[0]
        if section_group.endswith(".md"):
            section_group = "root"

        for sec in sections:
            body = clean_body(sec["body"])
            if len(body) < 80:
                # Headings with no real prose beneath them (section dividers,
                # pages that are only a list of links) add noise to retrieval.
                continue

            url = doc_url(rel_path)
            if sec["anchor"] and sec["level"] > 1:
                url = f"{url}#{sec['anchor']}"

            for part in split_long_text(body, size, overlap):
                chunk_id = f"c{len(chunks):05d}"
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": part,
                    "doc_title": doc_title,
                    "section": sec["title"] or doc_title,
                    "section_group": section_group,
                    "source_path": rel_path.replace(os.sep, "/"),
                    "url": url,
                    "n_chars": len(part),
                })

    return chunks, files_read


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=800,
                        help="Maximum characters per chunk (default 800)")
    parser.add_argument("--overlap", type=int, default=120,
                        help="Characters carried over between split pieces")
    args = parser.parse_args()

    result = build_chunks(args.size, args.overlap)
    if result is None:
        return
    chunks, files_read = result

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, f"chunks_{args.size}.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    sizes = [c["n_chars"] for c in chunks]
    groups = {}
    for c in chunks:
        groups[c["section_group"]] = groups.get(c["section_group"], 0) + 1

    print(f"Files read:        {files_read}")
    print(f"Chunks written:    {len(chunks)}")
    print(f"Chunk size target: {args.size} chars, overlap {args.overlap}")
    if sizes:
        print(f"Chunk chars:       min {min(sizes)}, "
              f"mean {sum(sizes)//len(sizes)}, max {max(sizes)}")
    print(f"Total characters:  {sum(sizes):,}")
    print("\nChunks per section group:")
    for group, count in sorted(groups.items(), key=lambda kv: -kv[1]):
        print(f"  {group:<14} {count}")
    print(f"\nWritten to {out_path}")


if __name__ == "__main__":
    main()