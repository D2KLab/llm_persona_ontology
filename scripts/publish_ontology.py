# Release publishing runbook:
# 1. From the repository root, install the dependency:
#      python3 -m pip install -r requirements.txt
# 2. Ensure owl:versionIRI and owl:versionInfo in src/llmp-ontology.ttl
#    contain the version to release.
# 3. Run the "Publish ontology and vocabularies" workflow manually with
#    release_version set to the version to publish. The workflow verifies
#    release metadata and availability, generates docs/releases/VERSION,
#    deploys GitHub Pages, and creates the vVERSION GitHub release.
#
# To refresh only the current files without creating a release, omit
# --release. The workflow runs this mode automatically on normal pushes to
# the default branch.

import argparse
import re
import shutil
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

from rdflib import Graph, URIRef
from rdflib.compare import isomorphic
from rdflib.namespace import OWL

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DOCS = ROOT / "docs"
VOCAB = DOCS / "vocab"
MODULES = VOCAB / "modules"
ONTOLOGY = URIRef("https://w3id.org/llm-persona")
BASE = "https://d2klab.github.io/llm_persona_ontology/"


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_bytes() != content:
        path.write_bytes(content)
        print(f"Updated {path.relative_to(ROOT)}")


def parse(data, fmt, base):
    return Graph().parse(data=data, format=fmt, publicID=base)


def matches(graph, data, fmt, path):
    # Ensure RDF means the same thing even in a release directory.
    return all(isomorphic(graph, parse(data, fmt, base)) for base in (
        BASE + path.relative_to(DOCS).as_posix(),
        "https://example.invalid/another/location/resource",
    ))


def write_graph(graph, path, formats):
    fmt = "turtle" if path.suffix == ".ttl" else "xml"
    if path.exists():
        try:
            if matches(graph, path.read_bytes(), fmt, path):
                return
        except Exception:
            pass

    for serializer in formats:
        try:
            data = graph.serialize(format=serializer, encoding="utf-8")
            if not matches(graph, data, fmt, path):
                raise ValueError("Round-trip graph mismatch")
            write(path, data)
            return
        except Exception as exc:
            if serializer == formats[-1]:
                raise
            print(f"{path.name}: {serializer} failed ({exc}); trying fallback")


def publish(source, destination):
    ttl = destination / source.name
    rdf = ttl.with_suffix(".rdf")
    data = source.read_bytes()
    graph = parse(data, "turtle", BASE + ttl.relative_to(DOCS).as_posix())
    if not matches(graph, data, "turtle", ttl):
        raise ValueError(f"{source.name}: location-dependent relative IRIs")
    write_graph(graph, rdf, ("pretty-xml", "xml"))
    write(ttl, data)
    return graph, [ttl, rdf]


def html_page(title, links):
    items = "\n".join(
        f'<li><a href="{escape(url, quote=True)}">{escape(label)}</a></li>'
        for label, url in links
    )
    return (f'<!doctype html>\n<html lang="en"><meta charset="utf-8">\n'
            f'<title>{escape(title)}</title><h1>{escape(title)}</h1>\n'
            f'<ul>\n{items}\n</ul></html>\n').encode("utf-8")


def publish_all():
    ontology, files = publish(SRC / "llmp-ontology.ttl", DOCS)
    sources = sorted(SRC.glob("llmp-*-skos.ttl"))
    if not sources:
        raise RuntimeError("No vocabulary modules found")

    combined = Graph()
    links = [("Combined vocabulary (Turtle)", "llmp-vocab.ttl"),
             ("Combined vocabulary (RDF/XML)", "llmp-vocab.rdf")]
    for source in sources:
        graph, module_files = publish(source, MODULES)
        combined += graph
        for prefix, namespace in graph.namespaces():
            combined.bind(prefix, namespace)
        for path in module_files:
            links.append((path.name, path.relative_to(VOCAB).as_posix()))
        files.extend(module_files)

    for name, formats in [("llmp-vocab.ttl", ("turtle",)),
                          ("llmp-vocab.rdf", ("pretty-xml", "xml"))]:
        path = VOCAB / name
        write_graph(combined, path, formats)
        files.append(path)

    index = VOCAB / "index.html"
    write(index, html_page("LLMP controlled vocabularies", links))
    files.append(index)
    print(f"Published {len(sources)} vocabulary modules ({len(combined)} triples)")
    return ontology, files


def normalize_html_ids():
    for path in DOCS.rglob("*.html"):
        if not path.is_file():
            continue
        content = path.read_bytes()
        try:
            html = content.decode("utf-8")
        except UnicodeDecodeError:
            continue
        normalized = html.replace('id="llmp:', 'id="')
        normalized = normalized.replace('#llmp:', '#')
        normalized_bytes = normalized.encode("utf-8")
        if normalized_bytes != content:
            write(path, normalized_bytes)


def create_release(version, ontology, files):
    release = DOCS / "releases" / version
    expected = URIRef(f"{ONTOLOGY}/{version}")
    if (ONTOLOGY, OWL.versionIRI, expected) not in ontology or not any(
        str(value) == version for value in ontology.objects(ONTOLOGY, OWL.versionInfo)
    ):
        raise ValueError("Release does not match ontology version metadata")

    release.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=release.parent) as tmp:
        stage = Path(tmp) / version
        stage.mkdir()
        for path in files:
            target = stage / path.relative_to(DOCS)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        (stage / "index.html").write_bytes(html_page(
            f"LLM Persona Ontology {version}", [
                ("Ontology (Turtle)", "llmp-ontology.ttl"),
                ("Ontology (RDF/XML)", "llmp-ontology.rdf"),
                ("Controlled vocabularies", "vocab/"),
            ]))
        if release.exists():
            raise FileExistsError(f"Release {version} already exists")
        stage.rename(release)
    print(f"Created release {version}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", metavar="VERSION")
    args = parser.parse_args()
    if args.release:
        if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", args.release):
            parser.error("Expected a version such as 1.0.0")
        if (DOCS / "releases" / args.release).exists():
            parser.error(f"Release {args.release} already exists")
    ontology, files = publish_all()
    normalize_html_ids()
    if args.release:
        create_release(args.release, ontology, files)


if __name__ == "__main__":
    main()
