"""Build mobile mockups of the figures on X: a thread and the opened photo.

thread.html follows measurements taken on 2026-12-24 from a public thread on x.com, loaded logged out in a
390 x 844 px mobile viewport: positions, sizes, type sizes, colours and the icon shapes in x_icons.json all come
from that page. photo.html is redrawn from memory, because X's photo viewer does not open without a login.
Neither page contains a screenshot. Run with the repository's virtualenv Python: it needs Pillow.
"""
import base64
import io
import json
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parent
GRAPHS = [('length_reduction_correctness', 'Graph 1'), ('training_tokens_correctness', 'Graph 2'),
          ('best_guess', 'Graph 3'), ('tulu_bands', 'Graph 4'), ('tulu_matched', 'Graph 5')]
NAMES = dict(GRAPHS)
STEMS = [stem for stem, _ in GRAPHS]
SYMBOLS = json.loads((HERE/'x_icons.json').read_text())


def data_uri(stem):
    """The figure at 1,200 px wide (about 3x a phone's width), embedded so each page is one file."""
    image = Image.open(FIGURES/f'{stem}.png').convert('RGB')
    image = image.resize((1200, round(image.height * 1200 / image.width)), Image.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, 'PNG', optimize=True)
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


IMAGES = {stem: data_uri(stem) for stem in STEMS}
# Each figure is embedded once and filled into every place that shows it.
FILL = ('<script>const figures=' + json.dumps(IMAGES) + ';'
        'document.querySelectorAll("[data-figure]").forEach(e=>{const u=figures[e.dataset.figure];'
        'if(e.tagName==="IMG")e.src=u;else e.style.backgroundImage="url("+u+")";});</script>')


def icon(name, size):
    view_box, shape = SYMBOLS[f'icon-{name}']
    return f'<svg viewBox="{view_box}" width="{size}" height="{size}" fill="currentColor">{shape}</svg>'


BACK = ('<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round"><path d="M15 5l-7 7 7 7"/></svg>')

# Sizes, offsets and colours below are the measured values, in CSS pixels on a 390 px wide viewport.
CSS = """
*{box-sizing:border-box}
body{margin:0;background:#e9edf0;color:#0f1419;-webkit-font-smoothing:antialiased;
  font-family:TwitterChirp,-apple-system,system-ui,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
.note{max-width:820px;margin:0 auto;padding:18px 16px 6px;font-size:14px;line-height:1.45;color:#3c4650}
.note h1{font-size:18px;margin:0 0 6px;color:#0f1419}
.note a{color:#1d6fb8}
.phone{width:390px;margin:14px auto 40px;background:#000;color:#fff;overflow:hidden;
  box-shadow:0 8px 30px rgba(15,20,25,.18)}
.bar{height:53px;display:flex;align-items:center;justify-content:center;position:relative;font-size:17px;font-weight:700}
.bar svg{position:absolute;left:24px;top:17px}
.dim{color:rgb(153,153,153)}
.post{position:relative;padding:12px 16px}
.post.focal{border-bottom:1px solid rgba(255,255,255,.2)}
.avatar{width:40px;height:40px;border-radius:9999px;background:linear-gradient(135deg,#8fa3c9,#3a4d7a);flex:none}
.who{font-size:15px;line-height:20px}
.who b{font-weight:600}
.focal .head{display:flex;gap:8px}
.focal .text{font-size:17px;line-height:24px;margin-top:14px}
.focal .media{margin-top:14px}
.focal .meta{margin-top:12px;font-size:15px;line-height:20px;color:rgb(153,153,153)}
.focal .meta b{font-size:14px;font-weight:600;color:#fff}
.focal .actions{margin-top:20px;height:20px;position:relative;color:rgb(153,153,153);font-size:13px}
.focal .actions span{position:absolute;top:0;display:flex;align-items:center;gap:4px;line-height:20px}
.reply .avatar{position:absolute;left:16px;top:12px}
.reply .line{position:absolute;left:35px;top:56px;bottom:0;width:2px;background:rgba(255,255,255,.15)}
.reply .body{margin-left:48px}
.reply .who{display:flex;gap:4px;white-space:nowrap}
.reply .text{font-size:15px;line-height:20px;margin-top:3px}
.reply .media{margin-top:12px}
.reply .actions{margin-top:12.6px;height:18.8px;position:relative;color:rgb(153,153,153);font-size:13px}
.reply .actions span{position:absolute;top:0;display:flex;align-items:center;gap:4px;line-height:18.8px}
.media img{display:block;width:100%;border-radius:16px;background:#fff}
.media.strip{display:flex;gap:6px;overflow-x:auto;margin-right:-16px;scrollbar-width:none}
.media.strip img{flex:none;width:246px;height:208.8px;object-fit:cover}
.end{padding:14px 16px 28px;font-size:13px;line-height:18px;color:rgb(153,153,153);border-top:1px solid rgba(255,255,255,.2)}
.screens{display:flex;flex-wrap:wrap;gap:28px;justify-content:center;padding:10px 12px 40px}
.screens figure{margin:0}
.screens figcaption{text-align:center;font-size:13px;color:#3c4650;margin-bottom:8px}
.viewer{width:390px;max-width:100%;height:844px;background:#000;color:#fff;border-radius:28px;overflow:hidden;
  display:flex;flex-direction:column;box-shadow:0 8px 30px rgba(15,20,25,.18)}
.viewer .top{display:flex;justify-content:space-between;padding:14px 16px}
.viewer .stage{flex:1;display:flex;align-items:center;overflow:hidden}
.viewer .stage img{display:block;width:100%}
.viewer .stage.zoom{align-items:stretch}
.viewer .stage.zoom div{flex:1;background-repeat:no-repeat;background-size:200% auto}
.viewer .row{display:flex;justify-content:space-between;padding:0 28px;margin:12px 0;font-size:13px}
.viewer .row span{display:flex;align-items:center;gap:4px}
.viewer .replybox{margin:6px 16px 26px;padding:10px 16px;border-radius:999px;background:#202327;color:#71767b;font-size:15px}
"""


def page(title, lede, body):
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{title}</title><style>{CSS}</style></head><body>'
            f'<div class="note"><h1>{title}</h1><p>{lede}</p></div>{body}{FILL}</body></html>')


def media(stems):
    images = ''.join(f'<img data-figure="{stem}" alt="{NAMES[stem]}">' for stem in stems)
    return f'<div class="media{" strip" if len(stems) > 1 else ""}">{images}</div>'


def placed(items):
    """Action icons at their measured left offsets."""
    return ''.join(f'<span style="left:{left}px">{icon(name, size)}{count}</span>' for name, size, left, count in items)


def focal(text, stem):
    actions = placed([('reply', 20, 4, '12'), ('repost', 20, 89.9, '48'), ('heart', 20, 175.8, '310'),
                      ('bookmark', 20, 261.8, ''), ('share-ios', 20, 336, '')])
    return ('<div class="post focal"><div class="head"><div class="avatar"></div><div class="who"><b>Your Name</b>'
            f'<div class="dim">@yourhandle</div></div></div><div class="text">{text}</div>{media([stem])}'
            '<div class="meta">10:39 AM · Dec 24, 2026 · <b>21K</b> Views</div>'
            f'<div class="actions">{actions}</div></div>')


def reply(text, stems, last=False):
    actions = placed([('reply', 18.8, 2, '2'), ('repost', 18.8, 65.5, '9'), ('heart', 18.8, 129, '64'),
                      ('bar-chart', 18.8, 192.5, '8K'), ('bookmark', 18.8, 254.6, ''), ('share-ios', 18.8, 290.6, '')])
    line = '' if last else '<div class="line"></div>'
    return (f'<div class="post reply"><div class="avatar"></div>{line}<div class="body"><div class="who"><b>Your Name'
            f'</b><span class="dim">@yourhandle</span><span class="dim">· Dec 24</span></div><div class="text">{text}'
            f'</div>{media(stems)}<div class="actions">{actions}</div></div></div>')


thread = (f'<div class="phone"><div class="bar">{BACK}Post</div>'
          + focal('Graph 1 opens the thread. Placeholder text for the first post, long enough to wrap onto a '
                  'second line.', STEMS[0])
          + ''.join(reply(f'{NAMES[stem]}. Placeholder text for this post in the thread.', [stem]) for stem in STEMS[1:])
          + reply('Alternative: graphs 4 and 5 in one post. Two images become a strip you swipe sideways.',
                  STEMS[3:], last=True)
          + '<div class="end">End of mockup.</div></div>')
(HERE/'thread.html').write_text(page(
    'The figures as an X thread (mobile mockup)',
    'Laid out from measurements of a real public thread on x.com, loaded logged out at 390 × 844 px on '
    '24 December 2026: spacing, image widths, type sizes, colours and icons are X\'s own. The opening post shows '
    'its image at 358 px wide, later posts at 310 px. The last post is an extra, showing how two images in one '
    'post appear. Names, text and counts are placeholders. <a href="photo.html">See the opened-photo view</a>.',
    thread))


def viewer(stem, label, zoom=None):
    if zoom:
        stage = f'<div class="stage zoom"><div data-figure="{stem}" style="background-position:{zoom}"></div></div>'
    else:
        stage = f'<div class="stage"><img data-figure="{stem}" alt="{NAMES[stem]}"></div>'
    row = ''.join(f'<span>{icon(name, 20)}{count}</span>' for name, count in
                  [('reply', '12'), ('repost', '48'), ('heart', '310'), ('bar-chart', '21K'), ('bookmark', ''),
                   ('share-ios', '')])
    return (f'<figure><figcaption>{label}</figcaption><div class="viewer"><div class="top">{BACK}'
            f'{icon("more-dots-hor", 20)}</div>{stage}<div class="row">{row}</div>'
            '<div class="replybox">Post your reply</div></div></figure>')


(HERE/'photo.html').write_text(page(
    'Figures opened on X (mobile mockup)',
    'Redrawn from memory, not measured: X\'s photo viewer does not open without a login, so this page could not '
    'be checked against the live site. The image fills the 390 px screen width on a black background. The last '
    'screen shows a 2x pinch zoom. <a href="thread.html">See the thread view</a>.',
    '<div class="screens">' + ''.join(viewer(stem, f'{NAMES[stem]}, opened') for stem in STEMS)
    + viewer('tulu_bands', 'Graph 4, pinched to 2x on the caption', zoom='0% 100%') + '</div>'))
for stale in ('feed.html', 'two_up.html'):
    (HERE/stale).unlink(missing_ok=True)
print('wrote', *(p.name for p in sorted(HERE.glob('*.html'))))
