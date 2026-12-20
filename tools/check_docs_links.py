"""Check pages and fragments in the VitePress build and published links in the READMEs."""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
import re
from urllib.parse import unquote, urljoin, urlsplit

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / 'docs/.vitepress/dist'
BASE = 'https://yakhyo.github.io/uniface/'


class _Page(HTMLParser):
    """Collect link destinations, IDs and the canonical URL of legacy redirects."""

    def __init__(self, file: Path) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.links: set[str] = set()
        self.canonical = ''
        self.feed(file.read_text(encoding='utf-8'))
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if anchor := values.get('id'):
            self.ids.add(anchor)
        if href := values.get('href'):
            if tag == 'a':
                self.links.add(href)
            if tag == 'link' and values.get('rel') == 'canonical':
                self.canonical = href


def main() -> None:
    """Resolve internal links and report the source of each missing page or fragment."""
    if not (DIST / 'index.html').is_file():
        raise SystemExit('Build the site first with npm --prefix docs run build')
    pages = {file.relative_to(DIST).as_posix(): _Page(file) for file in DIST.rglob('*.html')}
    sources = {name: page.links for name, page in pages.items()}
    for readme in ROOT.glob('README*.md'):
        sources[readme.name] = set(re.findall(re.escape(BASE) + r'[^\s)"<>]*', readme.read_text(encoding='utf-8')))

    errors = []
    checked = set()
    for source, links in sources.items():
        for href in sorted(links):
            target = urljoin(BASE + source, href)
            if not target.startswith(BASE):
                continue
            url = urlsplit(target)
            path = unquote(url.path.removeprefix(urlsplit(BASE).path))
            if not path or path.endswith('/'):
                path += 'index.html'
            anchor = unquote(url.fragment)
            checked.add((path, anchor))
            page = pages.get(path)
            if page and path.endswith('/index.html') and page.canonical.startswith(BASE):
                # Old directory-style links point to redirect files. Check the destination's IDs.
                page = pages.get(page.canonical.removeprefix(BASE))
            if page is None:
                if path.endswith('.html') or not (DIST / path).is_file():
                    errors.append(f'{source}: missing target {href}')
            elif anchor and anchor not in page.ids:
                errors.append(f'{source}: missing anchor {href}')
    if errors:
        raise SystemExit('\n'.join(errors))
    print(f'Checked {len(checked)} distinct local targets across the built site and READMEs.')


if __name__ == '__main__':
    main()
