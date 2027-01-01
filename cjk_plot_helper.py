import warnings
from pathlib import Path

from matplotlib import font_manager as fm, pyplot as plt


def configure_cjk_font():
    names = {f.name for f in fm.fontManager.ttflist}
    for name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Source Han Sans SC",
                 "Microsoft YaHei", "PingFang SC", "WenQuanYi Micro Hei", "SimHei"):
        if name in names:
            plt.rcParams.update({"font.family": name, "axes.unicode_minus": False})
            return fm.FontProperties(fname=fm.findfont(name, fallback_to_default=False))
    raise RuntimeError("请安装 Noto Sans CJK 字体")


def save_figure_verified(fig, out_path, cjk_prop, **kwargs):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for text in fig.findobj(match=plt.Text):
        prop = text.get_fontproperties().copy()
        prop.set_file(cjk_prop.get_file())
        text.set_fontproperties(prop)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*(Glyph|does not have a glyph).*")
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = []
        for label in fig.findobj(match=plt.Text):
            if not label.get_visible() or not label.get_text().strip():
                continue
            box = label.get_window_extent(renderer)
            if box.width <= 0 or box.height <= 0:
                continue
            if not (fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max)):
                raise ValueError(("文字越界", label.get_text()))
            for other, name in boxes:
                if box.overlaps(other):
                    raise ValueError(("文字重叠", name, label.get_text()))
            boxes.append((box, label.get_text()))
        fig.savefig(out_path, **kwargs)
    if not out_path.read_bytes().startswith(b"\x89PNG") or out_path.stat().st_size < 1024:
        raise ValueError(out_path)
    return out_path
