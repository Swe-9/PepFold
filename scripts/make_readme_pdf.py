# README.md -> docs/pdf/PepFold-README.pdf (GitHub rendering, images embedded, every link clickable).
# Usage: .venv/bin/python scripts/make_readme_pdf.py   (needs gh, playwright + Chrome)
import subprocess, re, os, asyncio, base64
md=open('README.md').read(); md=re.sub(r'^---\n.*?\n---\n', '', md, flags=re.S)
r=subprocess.run(['gh','api','markdown','-f','mode=markdown','-f','text='+md],capture_output=True,text=True)
assert r.returncode==0, r.stderr
html=r.stdout
mime={'png':'image/png','svg':'image/svg+xml'}
html=re.sub(r'src="(docs/readme/[a-z]+\.(png|svg))"', lambda m: f'src="data:{mime[m.group(2)]};base64,'+base64.b64encode(open(m.group(1),'rb').read()).decode()+'"', html)
GH='https://github.com/Swe-9/PepFold/blob/main/'
html=re.sub(r'href="(?!https?:|#|mailto:)([^"]+)"', lambda m: f'href="{GH}{m.group(1)}"', html)
html=html.replace('<details>','<details open>')
html=re.sub(r'(<p[^>]*>(?:(?!</p>).)*</p>\s*<div class="highlight[^"]*"[^>]*>.*?</div>)', r'<div class="keep">\1</div>', html, flags=re.S)
css='''@page { size: A4; margin: 14mm 15mm 16mm; }
body { margin: 0; }
.markdown-body { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; font-size: 9.6pt; line-height: 1.45; max-width: none; padding: 0; }
.markdown-body p, .markdown-body li { orphans: 3; widows: 3; }
.markdown-body h1 { font-size: 22pt; border: 0; margin: 4px 0 2px; }
.markdown-body h2 { font-size: 13.5pt; margin: 14px 0 8px; break-after: avoid; }
.markdown-body br + br { display: none; }
.keep { break-inside: avoid; }
.markdown-body img { max-width: 100%; border: 1px solid #d0d7de; border-radius: 6px; }
.markdown-body img[alt="PepFold logo"] { border: 0; width: 72px; }
.markdown-body img[alt^="PepFold result"] { width: 76%; }
.markdown-body img[src^="https://img.shields.io"] { border: 0; border-radius: 0; height: 18px; }
.markdown-body table { font-size: 8.6pt; display: table; width: 100%; break-inside: avoid; margin-bottom: 10px; }
.markdown-body table th, .markdown-body table td { padding: 3px 9px; }
.markdown-body pre { font-size: 7.9pt; white-space: pre-wrap; break-inside: avoid; padding: 10px 12px; }
.markdown-body details { break-before: page; }
.markdown-body details summary { list-style: none; font-size: 13.5pt; font-weight: 600; margin: 0 0 8px; padding-bottom: .3em; border-bottom: 1px solid #d8dee4; }
.markdown-body details summary::-webkit-details-marker { display: none; }
.markdown-body details img { width: 74%; display: block; margin: 2px auto 8px; break-inside: avoid; }
.markdown-body details p { break-after: avoid; margin: 6px 0 2px; }'''
open('logs/readme-print.html','w').write(f'''<html><head><meta charset=utf-8><title>PepFold README</title>
<link rel=stylesheet href="https://cdnjs.cloudflare.com/ajax/libs/github-markdown-css/5.5.1/github-markdown-light.min.css"><style>{css}</style></head>
<body><article class="markdown-body">{html}</article></body></html>''')
from playwright.async_api import async_playwright
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(channel='chrome',headless=True)
        pg=await b.new_page()
        await pg.goto('file://'+os.getcwd()+'/logs/readme-print.html', wait_until='networkidle', timeout=60000); await pg.wait_for_timeout(1500)
        info=await pg.evaluate('[[...document.images].filter(i=>!i.naturalWidth).length, document.links.length]')
        await pg.pdf(path='docs/pdf/PepFold-README.pdf', format='A4', print_background=True, prefer_css_page_size=True,
            display_header_footer=True, header_template='<span></span>',
            footer_template='<div style="font-family:Helvetica,Arial;font-size:8px;color:#888;width:100%;text-align:center">PepFold · README · page <span class="pageNumber"></span> of <span class="totalPages"></span></div>')
        print('broken images, links:', info); await b.close()
asyncio.run(main())
os.remove('logs/readme-print.html')
