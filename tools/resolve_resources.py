#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
#
# tools/resolve_resources.py
#
# Keeps the resources of the model descriptions (models/<name>/<name>.json)
# up to date with their sources. Standard library only.
#
# Who writes what, per resource:
#   by hand : source, repo, path or url, track (branch or commit to follow;
#             missing: the repository's default branch, written on --update)
#   by this : revision (git sources), sha256, size, date, etag (url sources)
#
# The date only changes when the file itself changes. A new commit in the
# tracked branch that leaves the file as it is changes nothing; the recorded
# revision still holds the same file.
#
#   python tools/resolve_resources.py            report what would change
#   python tools/resolve_resources.py --update   write the changes
#       --verify        also download every file at its recorded state and
#                       check its sha256 (slow: several GB)
#       --report FILE   write the report as Markdown (pull request body)
#       --list   FILE   write a Markdown table of all resources (releases)
#
# Exit code: 0 fine (changes or not), 2 errors (unreachable source, file
# gone, checksum mismatch with --verify).
#
# Environment: GITHUB_TOKEN (GitHub API rate limit), HF_TOKEN (optional).

import argparse, datetime, glob, hashlib, json, os, re, sys
import urllib.error, urllib.parse, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TODAY = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
USER_AGENT = "saga-deep-learning resource check"


###########################################################
# HTTP

def _request(url, method="GET", data=None, headers=None):
    h = {"User-Agent": USER_AGENT}
    if url.startswith("https://api.github.com/") and os.environ.get("GITHUB_TOKEN"):
        h["Authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"]
        h["Accept"] = "application/vnd.github+json"
    if url.startswith("https://huggingface.co/") and os.environ.get("HF_TOKEN"):
        h["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    h.update(headers or {})
    return urllib.request.Request(url, data=data, headers=h, method=method)

def http_json(url, data=None):
    if data is not None:
        data = urllib.parse.urlencode(data, doseq=True).encode()
    with urllib.request.urlopen(_request(url, "POST" if data else "GET", data), timeout=60) as r:
        return json.load(r)

def http_head(url):
    with urllib.request.urlopen(_request(url, "HEAD"), timeout=60) as r:
        return {k.lower(): v for k, v in r.headers.items()}

def http_sha256(url):
    # sha256 and size of a download, streamed (nothing is stored)
    h, n = hashlib.sha256(), 0
    with urllib.request.urlopen(_request(url), timeout=600) as r:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            h.update(chunk); n += len(chunk)
    return h.hexdigest(), n

###########################################################
# sources: commit of a branch and the identity of a file at a commit
#
# file_info() returns (id, sha256 or None, size): 'id' only has to change
# when the file's content changes (git blob or LFS oid); sha256 is given
# when the source knows it without a download (Hugging Face LFS files).

class GitHub:
    api = "https://api.github.com/repos/"

    def default_branch(self, repo):
        return http_json(self.api + repo)["default_branch"]

    def commit(self, repo, ref):
        return http_json(self.api + repo + "/commits/" + urllib.parse.quote(ref, safe=""))["sha"]

    def file_info(self, repo, rev, path):
        j = http_json(self.api + repo + "/contents/" + urllib.parse.quote(path) + "?ref=" + rev)
        return j["sha"], None, j.get("size")

    def url(self, repo, rev, path):   # as CDL_Tool_Base::Get_Resource_URL()
        return "https://raw.githubusercontent.com/%s/%s/%s" % (repo, rev, path)

class HuggingFace:
    api = "https://huggingface.co/api/models/"

    def default_branch(self, repo):
        return "main"

    def commit(self, repo, ref):
        return http_json(self.api + repo + "/revision/" + urllib.parse.quote(ref, safe=""))["sha"]

    def file_info(self, repo, rev, path):
        items = http_json(self.api + repo + "/paths-info/" + rev, {"paths": [path], "expand": "false"})
        item = next((i for i in items if i.get("path") == path), None)
        if item is None:
            raise RuntimeError("%s not found in %s at %s" % (path, repo, rev[:12]))
        lfs = item.get("lfs")
        if lfs:
            return lfs["oid"], lfs["oid"], lfs.get("size")   # LFS oid = sha256
        return item["oid"], None, item.get("size")

    def url(self, repo, rev, path):
        return "https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, path)

SOURCES = {"github": GitHub(), "huggingface": HuggingFace()}


###########################################################
# helpers

def format_size(n):
    if n is None:
        return None
    if n < 1e6:
        return "%d KB" % max(1, round(n / 1e3))
    if n < 1e9:
        return "%d MB" % round(n / 1e6)
    return "%.1f GB" % (n / 1e9)

def file_sha256(src, repo, rev, path, known):
    # sha256 of the file at rev: from the source if known, else downloaded
    if known:
        return known, None
    sha, n = http_sha256(src.url(repo, rev, path))
    return sha, n

def short(s, n=8):
    return (s or "-")[:n]


###########################################################
# checks, one resource each; return a dict of new field values ({} = none)

def check_git(res, verify, notes):
    src = SOURCES[res["source"]]
    repo, path = res["repo"], res["path"]
    new = {}

    track = res.get("track")
    if not track:
        track = new["track"] = src.default_branch(repo)
        notes.append("follows `%s` (default branch, newly recorded)" % track)

    rev = res.get("revision")

    if rev and not res.get("sha256"):
        # new resource with a chosen revision: record the file as it is there
        rev_id, rev_sha, rev_size = src.file_info(repo, rev, path)
        sha, n = file_sha256(src, repo, rev, path, rev_sha)
        new.update(sha256=sha, date=TODAY)
        size = format_size(n or rev_size)
        if size and ("size" in res or res.get("kind") == "weights"):
            new["size"] = size
        notes.append("new resource, sha256 `%s` recorded at `%s`" % (short(sha, 16), short(rev, 12)))
        return new

    head = src.commit(repo, track)

    if verify and rev and res.get("sha256"):
        sha, _ = file_sha256(src, repo, rev, path, src.file_info(repo, rev, path)[1])
        if sha != res["sha256"]:
            raise RuntimeError("checksum mismatch at the recorded revision %s: %s instead of %s"
                               % (short(rev, 12), short(sha, 16), short(res["sha256"], 16)))
        notes.append("verified")

    if head == rev:
        return new

    head_id, head_sha, head_size = src.file_info(repo, head, path)
    if rev:
        rev_id = src.file_info(repo, rev, path)[0]
        if rev_id == head_id and res.get("sha256"):
            return new   # newer commits, same file: keep the recorded revision

    sha, n = file_sha256(src, repo, head, path, head_sha)
    if sha == res.get("sha256"):
        return new       # different blob id, same content (e.g. LFS migration)

    new.update(revision=head, sha256=sha, date=TODAY)
    size = format_size(n or head_size)
    if size and ("size" in res or res.get("kind") == "weights"):
        new["size"] = size
    notes.append("file changed: `%s` → `%s`" % (short(rev, 12), short(head, 12)))
    return new

def check_url(res, verify, notes):
    url, new = res["url"], {}

    h = http_head(url)
    etag = h.get("etag") or ("last-modified: " + h["last-modified"] if h.get("last-modified") else None)

    # download and hash: verification asked for, the file changed (ETag), the
    # server gives no ETag, or no checksum is recorded yet (new resource)
    if verify or (etag and etag != res.get("etag") and res.get("etag")) or not etag or not res.get("sha256"):
        sha, n = http_sha256(url)
        if sha != res.get("sha256"):
            if verify and res.get("sha256") and res.get("etag") == etag:
                raise RuntimeError("checksum mismatch: %s instead of %s, without a change of the server's ETag"
                                   % (short(sha, 16), short(res.get("sha256"), 16)))
            new.update(sha256=sha, date=TODAY)
            if "size" in res or res.get("kind") == "weights":
                new["size"] = format_size(n)
            notes.append(("file changed: sha256 `%s` → `%s`" % (short(res.get("sha256"), 16), short(sha, 16)))
                         if res.get("sha256") else "new resource, sha256 `%s` recorded" % short(sha, 16))
        elif verify:
            notes.append("verified")

    if etag and etag != res.get("etag"):
        new["etag"] = etag
        if not res.get("etag") and "sha256" not in new:
            notes.append("server ETag recorded" + ("" if verify else " (not verified, run with --verify to be sure)"))
    return new

def check(res, verify):
    notes = []
    if res.get("managed_by"):
        return {}, ["downloaded by the Python package `%s`, not tracked here" % res["managed_by"]], False
    if res.get("source") in SOURCES:
        return check_git(res, verify, notes), notes, True
    if res.get("url"):
        return check_url(res, verify, notes), notes, True
    return {}, ["no source to check"], False


###########################################################
# editing the JSON text in place, keeping the hand-made layout
#
# Each resource is a multi-line object with one "key": value per line.
# Existing values are replaced; new keys go after an anchor key, aligned
# like their neighbours.

ANCHORS = {   # new key -> keys it should follow, first found wins
    "track"  : ["repo", "url"],
    "date"   : ["sha256", "size", "path", "url"],
    "etag"   : ["date", "sha256", "url"],
    "size"   : ["sha256", "path", "url"],
    "sha256" : ["size", "path", "url"],
    "revision": ["track", "repo"],
}

def _field_re(key=None):
    # groups: indent, key, padding, space, value, comma
    k = re.escape(key) if key else r'[^"]+'
    return re.compile(r'^(\s*)"(%s)"(\s*):(\s*)(.*?)(,?)\s*$' % k)

def _object_span(lines, res_id):
    pat = re.compile(r'^\s*"id"\s*:\s*"%s"\s*,?\s*$' % re.escape(res_id))
    for i, line in enumerate(lines):
        if pat.match(line):
            a = i
            while a > 0 and lines[a].strip() != "{":
                a -= 1
            b = i
            while b < len(lines) and not lines[b].strip().startswith("}"):
                b += 1
            if lines[a].strip() == "{" and b < len(lines):
                return a, b
    raise RuntimeError('resource "%s": expected a multi-line object' % res_id)

def set_field(lines, res_id, key, value):
    a, b = _object_span(lines, res_id)
    text = json.dumps(value, ensure_ascii=False)
    for i in range(a + 1, b):
        m = _field_re(key).match(lines[i])
        if m:
            lines[i] = '%s"%s"%s:%s%s%s\n' % (m.group(1), key, m.group(3), m.group(4), text, m.group(6))
            return
    # new key: after the first anchor found, else at the end
    at = None
    for anchor in ANCHORS.get(key, []):
        at = next((i for i in range(a + 1, b) if _field_re(anchor).match(lines[i])), None)
        if at is not None:
            break
    if at is None:
        at = b - 1
    m = _field_re().match(lines[at])
    indent = m.group(1)
    width = lines[at].index(":") - len(indent)          # key column incl. quotes and padding
    pad = " " * max(0, width - len(key) - 2)
    comma = m.group(6)
    if not comma:
        lines[at] = lines[at].rstrip("\n") + ",\n"
    lines.insert(at + 1, '%s"%s"%s: %s%s\n' % (indent, key, pad, text, comma))

def apply(path, changes):
    with open(path, encoding="utf-8") as f:
        lines = f.readlines()
    for res_id, fields in changes:
        for key, value in fields.items():
            set_field(lines, res_id, key, value)
    text = "".join(lines)
    # the result has to be valid and contain exactly the intended values
    d = json.loads(text)
    for res_id, fields in changes:
        res = next(r for r in d["resources"] if r.get("id") == res_id)
        for key, value in fields.items():
            if res.get(key) != value:
                raise RuntimeError("%s: %s.%s was not written correctly" % (path, res_id, key))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


###########################################################

def model_files(args):
    return args.files or sorted(glob.glob(os.path.join(ROOT, "models", "*", "*.json")))

def rel(path):
    return os.path.relpath(path, ROOT).replace(os.sep, "/")

def write_list(files, out):
    rows = ["| Model | Resource | Source | Revision | sha256 | Recorded |", "|---|---|---|---|---|---|"]
    for path in files:
        d = json.load(open(path, encoding="utf-8"))
        for r in d.get("resources", []):
            if r.get("managed_by"):
                where, rev, sha = "Python package `%s`" % r["managed_by"], "", ""
            else:
                where = ("%s `%s` › `%s`" % (r["source"], r["repo"], r["path"])) if r.get("source") in SOURCES else r.get("url", "")
                rev, sha = short(r.get("revision"), 12), short(r.get("sha256"), 16)
            rows.append("| %s | %s | %s | `%s` | `%s` | %s |" % (d.get("name", ""), r.get("name", r.get("id")), where, rev or "-", sha or "-", r.get("date", "-")))
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="*", help="model descriptions (default: models/*/*.json)")
    p.add_argument("--update", action="store_true", help="write the changes into the files")
    p.add_argument("--verify", action="store_true", help="download and check every recorded file")
    p.add_argument("--report", help="write a Markdown report")
    p.add_argument("--list", help="write a Markdown table of all resources and stop")
    args = p.parse_args()

    files = model_files(args)
    if args.list:
        write_list(files, args.list)
        return 0

    report, errors, changed = [], 0, 0
    for path in files:
        d = json.load(open(path, encoding="utf-8"))
        changes = []
        for res in d.get("resources", []):
            label = "%s › %s" % (d.get("name", rel(path)), res.get("name", res.get("id")))
            try:
                new, notes, tracked = check(res, args.verify)
            except (urllib.error.URLError, RuntimeError, KeyError, ValueError) as e:
                errors += 1
                report.append("- ❌ **%s**: %s" % (label, e))
                print("ERROR %s: %s" % (label, e), file=sys.stderr)
                continue
            if new:
                changes.append((res["id"], new))
                if "sha256" in new:
                    changed += 1
            mark = "🔄" if new and "sha256" in new else ("✏️" if new else ("✅" if tracked else "➖"))
            line = "- %s **%s**%s" % (mark, label, (": " + "; ".join(notes)) if notes else "")
            report.append(line)
            print(line)
        if changes and args.update:
            apply(path, changes)

    head = ("%d resource(s) changed upstream." % changed) if changed else "No resource changed upstream."
    if errors:
        head += " %d could not be checked." % errors
    text = "Weekly check of the model resources against their sources (`tools/resolve_resources.py`%s).\n\n%s\n\n%s\n\n" \
           "🔄 file changed · ✏️ only bookkeeping (track, etag) · ✅ unchanged · ➖ not tracked · ❌ error\n\n" \
           "Merging records the new state; the tools then load these files. See the wiki page " \
           "[Resources](https://github.com/sptzmllr/saga-deep-learning/wiki/Resources)." \
           % (" --verify" if args.verify else "", head, "\n".join(report))
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print("\n" + head)
    return 2 if errors else 0

if __name__ == "__main__":
    sys.exit(main())
