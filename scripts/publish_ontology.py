
from pathlib import Path
from rdflib import Graph
from rdflib.compare import isomorphic

ROOT = Path(__file__).resolve().parents[1]

SRC = ROOT / "src"
DOCS = ROOT / "docs"
VOCAB = DOCS / "vocab"
MODULES = VOCAB / "modules"


def write_if_changed(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)

    if not path.exists() or path.read_bytes() != content:
        path.write_bytes(content)
        print(f"Generated {path.relative_to(ROOT)}")


def write_graph(graph, path, formats):
    # Avoid rewriting semantically unchanged RDF files.
    if path.exists():
        try:
            existing = Graph().parse(path)
            if isomorphic(graph, existing):
                return
        except Exception:
            pass

    for rdf_format in formats:
        try:
            content = graph.serialize(
                format=rdf_format,
                encoding="utf-8"
            )

            reconstructed = Graph().parse(
                data=content,
                format=rdf_format
                if rdf_format != "pretty-xml" else "xml"
            )

            if not isomorphic(graph, reconstructed):
                raise ValueError("Graphs are not equivalent")

            write_if_changed(path, content)
            return

        except Exception as error:
            if rdf_format == formats[-1]:
                raise
            print(f"Serialization fallback: {error}")


def publish(source, destination):
    graph = Graph().parse(source, format="turtle")

    # Preserve the original Turtle file.
    write_if_changed(
        destination / source.name,
        source.read_bytes()
    )

    # Generate abbreviated RDF/XML.
    write_graph(
        graph,
        destination / source.with_suffix(".rdf").name,
        ("pretty-xml", "xml")
    )

    return graph


def main():
    # 1. Main ontology
    publish(SRC / "llmp-ontology.ttl", DOCS)

    # 2. Individual vocabulary modules
    combined = Graph()

    sources = sorted(SRC.glob("llmp-*-skos.ttl"))

    if not sources:
        raise RuntimeError("No vocabulary modules found")

    for source in sources:
        graph = publish(source, MODULES)

        combined += graph

        for prefix, namespace in graph.namespaces():
            combined.bind(prefix, namespace)

    # 3. Combined vocabulary
    write_graph(
        combined,
        VOCAB / "llmp-vocab.ttl",
        ("turtle",)
    )

    write_graph(
        combined,
        VOCAB / "llmp-vocab.rdf",
        ("pretty-xml", "xml")
    )

    print(f"Published {len(sources)} vocabulary modules")
    print(f"Combined vocabulary: {len(combined)} triples")


if __name__ == "__main__":
    main()
