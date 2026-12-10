#!/usr/bin/env python3
"""internal-scan: denylist gate for paths, file contents and commit metadata.

Complements gitleaks (credential regexes) with the internal-information
denylist: ops notes, ledgers, restore runbooks, prod dumps, env files, home and
host-volume paths, private addresses, router/VPN config, and personal
identifiers. Text inside `GIT binary patch` hunks is decoded and scanned as
the file it encodes, not as base85 noise.

Two rule sets:
  * public rules (below): generic, safe to publish;
  * private rules: usernames, emails, host/node names, internal ports,
    loaded at runtime from the first of
      $INTERNAL_DENYLIST            (TSV text, e.g. a CI secret)
      $INTERNAL_DENYLIST_FILE       (path to a TSV file)
      ~/.config/internal-scan/denylist.tsv
    TSV columns: SEVERITY, rule name, Python regex. `#` starts a comment.

Every regex in this file is written so the file never matches itself; the
scanner and its config are scanned like any other file.

Modes
  internal-scan.py --files [PATH...]    staged files (pre-commit); no paths = all staged
  internal-scan.py --commit-msg FILE    commit message (commit-msg hook)
  internal-scan.py --pre-push           commits being pushed (pre-commit pre-push env)
  internal-scan.py --range REV-RANGE    commits in a range, with their messages and identities
  internal-scan.py --all                every blob, path, message and identity in history

Exit 1 on any CREDENTIAL or INTERNAL match, 2 on usage errors.
--redact prints rule and location only (use it where logs are public).
--require-denylist fails when no private denylist is available.
"""
import argparse, os, re, subprocess, sys, zlib

# ------------------------------------------------------------------ public rules
PATH_RULES = [
    ('INTERNAL',   'ops-notes-dir',  r'(^|/)(notes|runbooks?|ledgers)/'),
    ('INTERNAL',   'ledger-file',    r'(?i)(^|/)[^/]*ledger[^/]*\.(md|txt)$'),
    ('INTERNAL',   'restore-file',   r'(?i)(^|/)[^/]*restore[^/]*\.(md|txt)$'),
    ('INTERNAL',   'prod-dump',      r'(?i)(^|/)[^/]*prod[^/]*\.txt$'),
    ('INTERNAL',   'env-file',       r'(^|/)\.env([.-][A-Za-z0-9]+)?$|(^|/)[^/]+\.env$'),
    ('INTERNAL',   'log-file',       r'(^|/)logs?/|\.log(\.[0-9a-z]+)?$'),
    ('INTERNAL',   'db-dump',        r'(?i)\.(sqlite3?|dump|sql)$'),
    ('CREDENTIAL', 'key-material',   r'(?i)(^|/)(\.ssh/|id_(rsa|ed25519|ecdsa)$|[^/]+\.(pem|key|p12|pfx)$)'),
    ('CREDENTIAL', 'creds-file',     r'(?i)(^|/)[^/]*(creds|credentials|secrets?|passwords?)[^/]*\.(txt|json|ya?ml|env|md)$'),
]

CONTENT_RULES = [
    ('CREDENTIAL', 'github-token',   r'gh[pousr]_[0-9A-Za-z]{36,}|github_pat_[0-9A-Za-z_]{40,}'),
    ('CREDENTIAL', 'private-key',    r'-----BEGIN ([A-Z]+ )?PRIVATE KEY( BLOCK)?-----|openssh-ke[y]-v1'),
    ('CREDENTIAL', 'service-key',    r'\b(AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z\-_]{35}|sk-(ant|proj|or-v1)[A-Za-z0-9\-_]{20,}|xox[baprs]-[0-9A-Za-z-]{10,}|[0-9]{9,10}:AA[A-Za-z0-9_\-]{30,}|hf_[A-Za-z0-9]{30,})'),
    ('CREDENTIAL', 'secret-assign',  r'(?i)\b(api[_-]?key|secret|passwd|password|access[_-]?key|client[_-]?secret)\b\s*[:=]\s*["\x27]?[A-Za-z0-9/+._~\-]{20,}'),
    ('CREDENTIAL', 'cred-url',       r'[a-zA-Z][a-zA-Z0-9+.-]*://[^/\s:@"\x27<>]{2,}:[^/\s:@"\x27<>]{4,}@[a-zA-Z0-9.\-]+'),
    ('CREDENTIAL', 'vpn-key',        r'(?im)^\s*(private[k]ey|preshared[k]ey)\s*=\s*[A-Za-z0-9+/=]{40,}'),
    ('INTERNAL',   'home-path',      r'(?<![\w.$}])/home/[a-z_][a-z0-9_.-]*'),
    ('INTERNAL',   'host-volume',    r'(?<![\w.$}])/(mnt|models|root|srv)/[A-Za-z0-9._-]+'),
    ('INTERNAL',   'private-ip',     r'(?<![\d.])(10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}|192\.168\.[0-9]{1,3}\.[0-9]{1,3}|172\.(1[6-9]|2[0-9]|3[01])\.[0-9]{1,3}\.[0-9]{1,3}|100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]{1,3}\.[0-9]{1,3})(?![\d./-])'),
    ('INTERNAL',   'router-config',  r'(?i)\b(allowed[i]ps|listen[p]ort|interface\s+w[g][0-9]|ppp[o]e|dns[m]asq|odh[c]pd|uci\s+s[e]t|port-for[w]ard)\b|/dev/infini[b]and|\bro[c]e[pP][0-9]+[a-z0-9]*\b'),
    ('INTERNAL',   'ssh-material',   r'ssh-(rsa|ed25519)\s+AAAA[0-9A-Za-z+/]{20,}|ecdsa-sha2-nistp[0-9]+\s+AAAA|authorized[_]keys'),
    ('INTERNAL',   'gpu-uuid',       r'\b(GPU|MIG)-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b'),
]

# Per-match allowlist: a match equal to one of these is a documented
# placeholder or a container-side path, not host information.
ALLOW_MATCH = re.compile(
    r'/home/(me|user|username|you|runner|<[^>]*>?)'
    r'|/models/(fn|draft)|/root/\.cache'
)

IDENT_RULES = [  # commit author/committer identities
    ('INTERNAL', 'non-noreply-email', r'<(?![0-9]+\+[A-Za-z0-9-]+@users\.noreply\.github\.com>)[^<>]*@[^<>]*>\s*$'),
]

BINARY_HUNK = re.compile(r'^(literal|delta) ([0-9]+)$')
B85 = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&()*+-;<=>?@^_`{|}~'
B85_INDEX = {c: i for i, c in enumerate(B85)}


def compile_rules(rules):
    return [(s, n, re.compile(p)) for s, n, p in rules]


def load_private():
    text = os.environ.get('INTERNAL_DENYLIST', '')
    src = 'INTERNAL_DENYLIST'
    if not text.strip():
        for path in (os.environ.get('INTERNAL_DENYLIST_FILE', ''),
                     os.path.expanduser('~/.config/internal-scan/denylist.tsv')):
            if path and os.path.isfile(path):
                text, src = open(path, encoding='utf-8').read(), path
                break
    rules = []
    for ln in text.splitlines():
        if not ln.strip() or ln.lstrip().startswith('#'):
            continue
        sev, name, rx = ln.split('\t', 2)
        rules.append((sev.strip(), name.strip(), rx.strip()))
    return compile_rules(rules), (src if rules else None)


class Scanner:
    def __init__(self, redact, private):
        self.redact = redact
        self.content = compile_rules(CONTENT_RULES) + private
        self.paths = compile_rules(PATH_RULES)
        self.idents = compile_rules(IDENT_RULES)
        self.bad = 0
        self.seen = set()

    def report(self, sev, rule, kind, where, line, sample):
        key = (sev, rule, kind, where, line)
        if key in self.seen:
            return
        self.seen.add(key)
        if sev in ('CREDENTIAL', 'INTERNAL'):
            self.bad += 1
        tail = '' if self.redact else '\t' + sample.strip()[:120]
        print(f'{sev}\t{rule}\t{kind}\t{where}\t{line}{tail}')

    def text(self, where, text, kind='content', severities=None):
        for i, line in enumerate(text.splitlines(), 1):
            for sev, rule, rx in self.content:
                if severities and sev not in severities:
                    continue
                for m in rx.finditer(line):
                    if not ALLOW_MATCH.fullmatch(m.group().lstrip()):
                        self.report(sev, rule, kind, where, i, line)
                        break

    def path(self, path):
        for sev, rule, rx in self.paths:
            if rx.search(path):
                self.report(sev, rule, 'path', path, '', '')

    def blob(self, path, data):
        if b'\0' in data[:8192]:
            # binary: only credentials are meaningful in decoded bytes
            self.text(path, data.decode('latin-1'), 'binary', {'CREDENTIAL'})
            return
        text = data.decode('utf-8', 'replace')
        if 'GIT binary patch' in text:
            text = self.split_binary_hunks(path, text)
        self.text(path, text)

    def split_binary_hunks(self, path, text):
        """Scan each base85 hunk as the bytes it encodes; blank it in the text."""
        lines = text.split('\n')
        out, i = [], 0
        while i < len(lines):
            m = BINARY_HUNK.match(lines[i]) if i and lines[i - 1] in ('GIT binary patch', '') else None
            if not m:
                out.append(lines[i]); i += 1; continue
            start, enc = i + 1, []
            j = start
            while j < len(lines) and lines[j]:
                enc.append(lines[j]); j += 1
            data = decode_b85_hunk(enc)
            if data is None:
                self.report('INTERNAL', 'undecodable-binary-hunk', 'binary', path, start, '')
            else:
                self.blob(f'{path}:binary@{start}', data)
            out.extend([lines[i]] + [''] * (j - start))
            i = j
        return '\n'.join(out)

    def ident(self, where, ident):
        for sev, rule, rx in self.idents:
            if rx.search(ident):
                self.report(sev, rule, 'identity', where, '', ident)
        self.text(where, ident, 'identity')


def decode_b85_hunk(lines):
    raw = bytearray()
    try:
        for ln in lines:
            c = ln[0]
            n = ord(c) - ord('A') + 1 if 'A' <= c <= 'Z' else ord(c) - ord('a') + 27
            chunk = bytearray()
            body = ln[1:]
            for k in range(0, len(body), 5):
                acc = 0
                for ch in body[k:k + 5]:
                    acc = acc * 85 + B85_INDEX[ch]
                chunk += acc.to_bytes(4, 'big')
            raw += chunk[:n]
        return zlib.decompress(bytes(raw))
    except (KeyError, ValueError, IndexError, zlib.error, OverflowError):
        return None


def git(*args, check=True):
    r = subprocess.run(['git', *args], capture_output=True)
    if check and r.returncode != 0:
        print(f"internal-scan: git {' '.join(args[:3])} failed: "
              f"{r.stderr.decode('utf-8', 'replace').strip()[:200]}", file=sys.stderr)
        sys.exit(2)
    return r.stdout


def scan_commits(sc, rev_args):
    revs = git('rev-list', *rev_args).split()
    blobs = set()
    for rev in revs:
        r = rev.decode()
        meta = git('show', '-s', '--format=%an <%ae>%x00%cn <%ce>%x00%B', r).decode('utf-8', 'replace')
        author, committer, msg = meta.split('\0', 2)
        sc.ident(f'{r[:12]}:author', author)
        sc.ident(f'{r[:12]}:committer', committer)
        sc.text(f'{r[:12]}:message', msg, 'message')
        # every blob the commit introduces (root commits: the whole tree)
        out = git('diff-tree', '-r', '--root', '--no-commit-id', '-z', '--diff-filter=AMRCT', r)
        parts = out.split(b'\0')
        k = 0
        while k + 1 < len(parts):
            fields, path = parts[k].split(), parts[k + 1].decode('utf-8', 'replace')
            k += 2
            if fields[-1].startswith((b'R', b'C')):
                path = parts[k].decode('utf-8', 'replace'); k += 1
            oid = fields[3].decode()
            sc.path(path)
            if (oid, path) not in blobs and fields[1] != b'160000':
                blobs.add((oid, path))
                sc.blob(path, git('cat-file', 'blob', oid))
    return len(revs)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--files', nargs='*')
    g.add_argument('--commit-msg', metavar='FILE')
    g.add_argument('--pre-push', action='store_true')
    g.add_argument('--range')
    g.add_argument('--all', action='store_true')
    ap.add_argument('--redact', action='store_true')
    ap.add_argument('--require-denylist', action='store_true')
    a = ap.parse_args()

    private, src = load_private()
    if src is None:
        msg = 'internal-scan: no private denylist loaded (public rules only)'
        if a.require_denylist:
            print(msg + '; --require-denylist set', file=sys.stderr)
            return 2
        print('warning: ' + msg, file=sys.stderr)
    sc = Scanner(a.redact, private)

    if a.files is not None:
        paths = a.files or [p.decode() for p in git('diff', '--cached', '--name-only', '-z').split(b'\0') if p]
        for p in paths:
            sc.path(p)
            if os.path.isfile(p):
                sc.blob(p, open(p, 'rb').read())
        for var in ('GIT_AUTHOR_IDENT', 'GIT_COMMITTER_IDENT'):
            ident = git('var', var, check=False).decode('utf-8', 'replace').rsplit('>', 1)[0] + '>'
            sc.ident(var.lower(), ident)
    elif a.commit_msg:
        sc.text('commit message', open(a.commit_msg, encoding='utf-8', errors='replace').read(), 'message')
    elif a.pre_push:
        frm, to = os.environ.get('PRE_COMMIT_FROM_REF', ''), os.environ.get('PRE_COMMIT_TO_REF', '') or 'HEAD'
        new = not frm or set(frm) == {'0'}
        scan_commits(sc, [to, '--not', '--remotes'] if new else [f'{frm}..{to}'])
    elif a.range:
        scan_commits(sc, [a.range])
    else:
        n = scan_commits(sc, ['--all'])
        print(f'internal-scan: {n} commit(s) in full history', file=sys.stderr)

    print(f'internal-scan: {sc.bad} blocking match(es)'
          + ('' if src is None else ' (private denylist loaded)'), file=sys.stderr)
    return 1 if sc.bad else 0


if __name__ == '__main__':
    sys.exit(main())
