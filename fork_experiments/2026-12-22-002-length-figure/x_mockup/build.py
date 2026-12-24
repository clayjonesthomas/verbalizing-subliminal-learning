"""Build two hand-drawn mockups of the figures on X's mobile layout: the feed and the opened photo.

The X interface here is redrawn in HTML and CSS from its public layout rules; it contains no screenshots.
Run with the repository's virtualenv Python: it needs Pillow.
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


def data_uri(stem):
    """The figure at 1,200 px wide (about 3x a phone's width), embedded so each page is one file."""
    image = Image.open(FIGURES/f'{stem}.png').convert('RGB')
    image = image.resize((1200, round(image.height * 1200 / image.width)), Image.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, 'PNG', optimize=True)
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode(), image.width / image.height


IMAGES = {stem: data_uri(stem) for stem, _ in GRAPHS}

ICONS = {
    'reply': '<path d="M4 5h16v11H10l-4 4v-4H4z"/>',
    'repost': '<path d="M7 7h9v7m0 0-3-3m3 3 3-3M17 17H8v-7m0 0 3 3m-3-3-3 3"/>',
    'like': '<path d="M12 20s-7-4.4-7-9.5A3.8 3.8 0 0 1 12 8a3.8 3.8 0 0 1 7 2.5C19 15.6 12 20 12 20z"/>',
    'views': '<path d="M5 20V11M10 20V4M15 20v-7M20 20V8"/>',
    'bookmark': '<path d="M6 4h12v16l-6-4-6 4z"/>',
    'share': '<path d="M12 15V4m0 0-4 4m4-4 4 4M5 14v5h14v-5"/>',
    'back': '<path d="M20 12H5m0 0 6-6m-6 6 6 6"/>',
    'more': '<circle cx="5" cy="12" r="1.4"/><circle cx="12" cy="12" r="1.4"/><circle cx="19" cy="12" r="1.4"/>',
    'home': '<path d="M4 11 12 4l8 7v9h-5v-6H9v6H4z"/>',
    'search': '<circle cx="11" cy="11" r="6"/><path d="m16 16 4 4"/>',
    'bell': '<path d="M6 17V11a6 6 0 0 1 12 0v6l2 2H4zM10 21h4"/>',
    'mail': '<path d="M3 6h18v12H3zM3 7l9 7 9-7"/>',
}


def icon(name, size=18):
    return (f'<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="currentColor" '
            f'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')


CSS = """
*{box-sizing:border-box}
body{margin:0;background:#e9edf0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  color:#0f1419;-webkit-font-smoothing:antialiased}
.note{max-width:820px;margin:0 auto;padding:18px 16px 6px;font-size:14px;line-height:1.45;color:#3c4650}
.note h1{font-size:18px;margin:0 0 6px;color:#0f1419}
.note a{color:#1d6fb8}
.note button{font:inherit;padding:5px 12px;border-radius:999px;border:1px solid #b8c2cc;background:#fff;cursor:pointer}
.phone{width:390px;max-width:100%;margin:14px auto 40px;background:var(--bg);color:var(--ink);border-radius:28px;
  overflow:hidden;box-shadow:0 8px 30px rgba(15,20,25,.18);--bg:#fff;--ink:#0f1419;--dim:#536471;--line:#eff3f4}
.dark .phone{--bg:#000;--ink:#e7e9ea;--dim:#71767b;--line:#2f3336}
.status{display:flex;justify-content:space-between;padding:12px 26px 4px;font-size:14px;font-weight:600}
.top{display:flex;align-items:center;justify-content:space-between;padding:6px 16px}
.avatar{width:40px;height:40px;border-radius:50%;background:linear-gradient(135deg,#8fa3c9,#3a4d7a);flex:none}
.avatar.small{width:32px;height:32px}
.logo{font-size:22px;font-weight:700}
.tabs{display:flex;border-bottom:1px solid var(--line)}
.tabs div{flex:1;text-align:center;padding:12px 0;font-size:15px;font-weight:500;color:var(--dim)}
.tabs .on{color:var(--ink);font-weight:700;box-shadow:inset 0 -4px 0 -1px #1d9bf0}
.post{display:flex;gap:12px;padding:12px 16px;border-bottom:1px solid var(--line)}
.body{flex:1;min-width:0}
.who{font-size:15px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.who b{font-weight:700}.who span{color:var(--dim)}
.text{font-size:15px;line-height:20px;margin:2px 0 10px}
.media{border:1px solid var(--line);border-radius:16px;overflow:hidden;display:grid;gap:2px;background:var(--line)}
.media img{display:block;width:100%;height:100%;object-fit:cover;background:#fff}
.media.one img{height:auto}
.media.two{grid-template-columns:1fr 1fr}
.media.two img{aspect-ratio:7/8}
.crops{display:flex;flex-wrap:wrap;gap:24px;justify-content:center;padding:10px 12px 40px}
.crops figure{margin:0;width:390px;max-width:100%}
.crops figcaption{font-size:13px;color:#3c4650;margin-bottom:8px}
.crop{position:relative;border:1px solid #cfd6dc;background:#fff}
.crop img{display:block;width:100%}
.crop i{position:absolute;top:0;bottom:0;background:rgba(15,20,25,.62)}
.crop b{position:absolute;top:0;bottom:0;border:2px solid #1d9bf0}
.media.three{grid-template-columns:1fr 1fr;grid-template-rows:1fr 1fr;aspect-ratio:16/9}
.media.three img:first-child{grid-row:1/3}
.media.four{grid-template-columns:1fr 1fr;grid-template-rows:1fr 1fr;aspect-ratio:16/9}
.media.two img,.media.three img,.media.four img{min-height:0}
.actions{display:flex;justify-content:space-between;color:var(--dim);margin-top:10px;font-size:13px;max-width:300px}
.actions span{display:flex;align-items:center;gap:4px}
.nav{display:flex;justify-content:space-around;padding:10px 0 22px;border-top:1px solid var(--line)}
.screens{display:flex;flex-wrap:wrap;gap:28px;justify-content:center;padding:10px 12px 40px}
.screens figure{margin:0}
.screens figcaption{text-align:center;font-size:13px;color:#3c4650;margin-bottom:8px}
.viewer{width:390px;max-width:100%;height:844px;background:#000;color:#fff;border-radius:28px;overflow:hidden;
  display:flex;flex-direction:column;box-shadow:0 8px 30px rgba(15,20,25,.18)}
.viewer .top{padding:8px 16px}
.viewer .stage{flex:1;display:flex;align-items:center;overflow:hidden}
.viewer .stage img{display:block;width:100%}
.viewer .stage.zoom{align-items:stretch}
.viewer .stage.zoom div{flex:1;background-repeat:no-repeat;background-size:200% auto}
.viewer .actions{max-width:none;color:#fff;padding:0 28px;margin:12px 0}
.viewer .replybox{margin:6px 16px 26px;padding:10px 16px;border-radius:999px;background:#202327;color:#71767b;font-size:15px}
"""

# Each figure is embedded once and filled into every place that shows it.
FILL = ('<script>const figures=' + json.dumps({stem: uri for stem, (uri, _) in IMAGES.items()}) + ';'
        'document.querySelectorAll("[data-figure]").forEach(e=>{const u=figures[e.dataset.figure];'
        'if(e.tagName==="IMG")e.src=u;else e.style.backgroundImage="url("+u+")";});</script>')
TOGGLE = ('<button onclick="document.body.classList.toggle(\'dark\');">Switch light / dark</button>')


def page(title, lede, body):
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{title}</title><style>{CSS}</style></head><body>'
            f'<div class="note"><h1>{title}</h1><p>{lede}</p></div>{body}{FILL}</body></html>')


def actions():
    return ('<div class="actions">' + ''.join(f'<span>{icon(name)}{count}</span>' for name, count in
            [('reply', '12'), ('repost', '48'), ('like', '310'), ('views', '21K')])
            + f'<span>{icon("bookmark")}{icon("share")}</span></div>')


def post(text, stems):
    layout = {1: 'one', 2: 'two', 3: 'three', 4: 'four'}[len(stems)]
    images = ''.join(f'<img data-figure="{stem}" alt="{stem}">' for stem in stems)
    return ('<div class="post"><div class="avatar"></div><div class="body">'
            '<div class="who"><b>Your Name</b> <span>@yourhandle · 2h</span></div>'
            f'<div class="text">{text}</div><div class="media {layout}">{images}</div>{actions()}</div></div>')


names = dict(GRAPHS)
stems = [stem for stem, _ in GRAPHS]
feed = ('<div class="phone"><div class="status"><span>9:41</span><span>5G ▮</span></div>'
        '<div class="top"><div class="avatar small"></div><div class="logo">𝕏</div><span style="width:32px"></span></div>'
        '<div class="tabs"><div class="on">For you</div><div>Following</div></div>'
        + ''.join(post(f'{names[stem]}, posted alone. Placeholder post text.', [stem]) for stem in stems)
        + post('Graphs 1 and 2 in one post. Each is cropped to a 7:8 cell.', stems[:2])
        + post('Graphs 4 and 5 in one post. Each is cropped to a 7:8 cell.', stems[3:])
        + post('Graphs 1, 3, 4 and 5 in one post, the most X allows. Each is cropped to a wide cell.',
               [stems[0], stems[2], stems[3], stems[4]])
        + '<div class="nav">' + ''.join(icon(name, 24) for name in ['home', 'search', 'bell', 'mail']) + '</div></div>')

(HERE/'feed.html').write_text(page(
    'Figures in the X feed (mobile mockup)',
    'A redrawn mockup at a 390 px phone width, not a screenshot. The image column in the feed is about 306 px '
    'wide. The first five posts show each figure alone; the last two show how several images in one post are '
    'cropped. <a href="photo.html">See the opened-photo view</a> or <a href="two_up.html">what a '
    'two-image post keeps of each figure</a>. ' + TOGGLE, feed))


def viewer(stem, label, zoom=None):
    if zoom:
        stage = f'<div class="stage zoom"><div data-figure="{stem}" style="background-position:{zoom}"></div></div>'
    else:
        stage = f'<div class="stage"><img data-figure="{stem}" alt="{stem}"></div>'
    return (f'<figure><figcaption>{label}</figcaption><div class="viewer">'
            '<div class="status"><span>9:41</span><span>5G ▮</span></div>'
            f'<div class="top">{icon("back", 22)}{icon("more", 22)}</div>{stage}{actions()}'
            '<div class="replybox">Post your reply</div></div></figure>')


photo = ('<div class="screens">' + ''.join(viewer(stem, f'{names[stem]}, opened') for stem in stems)
         + viewer('tulu_bands', 'Graph 4, pinched to 2x on the caption', zoom='0% 100%') + '</div>')
(HERE/'photo.html').write_text(page(
    'Figures opened on X (mobile mockup)',
    'A redrawn mockup of the photo view after tapping an image, on a 390 × 844 px phone, not a screenshot. The '
    'image fills the screen width on a black background whatever the app theme. The last screen shows a 2x pinch '
    'zoom. <a href="feed.html">See the feed view</a>.', photo))


def crop(stem):
    """The figure with the centred 7:8 window a two-image post shows; the shaded sides are cut off."""
    kept = 100 * (7 / 8) / IMAGES[stem][1]
    side = (100 - kept) / 2
    return (f'<figure><figcaption>{names[stem]}: a two-image post shows the middle {kept:.0f}% of its width'
            f'</figcaption><div class="crop"><img data-figure="{stem}" alt="{stem}">'
            f'<i style="left:0;width:{side:.2f}%"></i><i style="right:0;width:{side:.2f}%"></i>'
            f'<b style="left:{side:.2f}%;width:{kept:.2f}%"></b></div></figure>')


(HERE/'two_up.html').write_text(page(
    'What a two-image post keeps (mobile mockup)',
    'Each cell of a two-image post is 7:8, slightly taller than wide, and X fills it from the centre of the image. '
    'The blue outline is what shows in the feed; the shaded sides are cut off until the image is opened. '
    '<a href="feed.html">See the feed view</a>.',
    '<div class="crops">' + ''.join(crop(stem) for stem in stems) + '</div>'))
print('wrote', *(p.name for p in sorted(HERE.glob('*.html'))))
