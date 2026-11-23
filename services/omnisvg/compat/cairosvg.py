"""
Remplaçant minimal de CairoSVG quand la bibliothèque système libcairo manque (Mac sans Homebrew).

Le code d'OmniSVG n'utilise `cairosvg.svg2png` que pour rendre un candidat et vérifier qu'il n'est pas
vide. resvg (roue Python autonome, sans dépendance système) suffit pour cela. Ce module n'est chargé
par `server.py` que si le vrai CairoSVG ne s'importe pas. L'image Docker garde le vrai CairoSVG.
"""
import resvg_py


def svg2png(bytestring=None, url=None, write_to=None, output_width=None, output_height=None, **_ignored):
    if bytestring is None and url is None:
        raise ValueError("svg2png : bytestring ou url requis")
    svg = bytestring.decode("utf-8") if isinstance(bytestring, (bytes, bytearray)) else bytestring
    data = resvg_py.svg_to_bytes(
        svg_string=svg,
        svg_path=url if svg is None else None,
        width=int(output_width) if output_width else None,
        height=int(output_height) if output_height else None,
        skip_system_fonts=True,
    )
    png = bytes(data)
    if write_to:
        with open(write_to, "wb") as handle:
            handle.write(png)
        return None
    return png
