#!/usr/bin/env python3
"""Retrieval through /v1/embeddings (#390): each query has one right passage among business texts and distractors.

embed_recall.py URL [--key KEY] [--save OUT.json] [--against OTHER.json]
"""
import argparse
import json
import pathlib
import re
import time
import urllib.request

INSTRUCT = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
PAIRS = [
    ("Quanto tempo ho per restituire un prodotto?", "I resi sono accettati entro quattordici giorni dalla consegna, con imballo integro e scontrino."),
    ("Quando si paga la fattura?", "Il pagamento avviene con bonifico bancario a trenta giorni data fattura fine mese."),
    ("Chi approva le ferie?", "Le richieste di assenza vengono validate dal responsabile di reparto tramite il portale dipendenti."),
    ("Come faccio l'inventario?", "Per la conta fisica delle giacenze aprire l'app Magazzino, inserire le quantità contate e applicare le rettifiche."),
    ("Il cliente non ha pagato, cosa faccio?", "Per i crediti scaduti si invia un primo sollecito dopo dieci giorni e la messa in mora dopo sessanta."),
    ("Costo di spedizione in Sardegna", "Per le isole il corriere applica un supplemento di dodici euro a collo sul trasporto."),
    ("Come si crea un ordine di produzione?", "La fabbricazione parte dalla distinta base: scegliere l'articolo finito, la quantità e confermare per riservare i componenti."),
    ("Garanzia sui macchinari", "Le attrezzature sono coperte per ventiquattro mesi contro i difetti di fabbricazione, esclusi i pezzi soggetti a usura."),
    ("Come cambio la password?", "Le credenziali di accesso si modificano dal proprio profilo utente, nella scheda sicurezza."),
    ("Aliquota IVA per l'export extra UE", "Le cessioni fuori dal territorio comunitario sono non imponibili ai sensi dell'articolo 8."),
    ("Orario di apertura del deposito", "Il magazzino riceve le merci dal lunedì al venerdì, dalle sette e trenta alle sedici."),
    ("Sconto per grandi quantità", "Oltre i cento pezzi il listino prevede una riduzione del dodici per cento sul prezzo unitario."),
    ("Which supplier do we use for screws?", "La viteria e la bulloneria vengono acquistate dal fornitore Rossi Minuterie, con consegna settimanale."),
    ("How do I cancel a confirmed quotation?", "Un preventivo già confermato si annulla dal menu azioni dell'ordine, prima che la consegna sia validata."),
    ("Who do I call if the machine stops?", "In caso di fermo impianto contattare il servizio di manutenzione, reperibile ventiquattro ore su ventiquattro."),
    ("Rimborso chilometrico", "Chi usa la propria auto per lavoro riceve quarantadue centesimi per ogni chilometro percorso, su nota spese."),
    ("Documenti per assumere un nuovo dipendente", "All'ingresso in azienda servono carta d'identità, codice fiscale, coordinate bancarie e modulo per le detrazioni."),
    ("Merce arrivata rotta", "I danni da trasporto vanno annotati sul documento del corriere e segnalati con foto entro otto giorni."),
    ("Temperatura di conservazione delle vernici", "I prodotti a base solvente si tengono tra cinque e trenta gradi, lontano da fonti di calore."),
    ("Come collego la banca alla contabilità?", "La sincronizzazione dei movimenti di conto corrente si attiva dalla configurazione del giornale bancario."),
    ("Quanto dura il periodo di prova?", "Nei primi sei mesi dall'assunzione ciascuna parte può recedere senza preavviso."),
    ("Lead time for custom furniture", "I mobili su misura vengono consegnati in otto settimane dall'approvazione del disegno."),
    ("Dove vedo il margine di una vendita?", "La redditività di ogni ordine compare in fondo alle righe, come differenza tra prezzo e costo."),
    ("Provvigioni degli agenti", "Alla rete commerciale spetta il cinque per cento dell'imponibile incassato, liquidato ogni trimestre."),
]


def distractors(n):
    """Paragraphs of the repository's own documentation."""
    out = []
    for f in sorted((pathlib.Path(__file__).parent.parent / "docs").glob("*.md")):
        for p in re.split(r"\n\s*\n", f.read_text()):
            p = " ".join(p.split())
            if 60 < len(p) < 260 and p[0].isalpha():
                out.append(p)
    return out[:: max(1, len(out) // n)][:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--key")
    ap.add_argument("--save")
    ap.add_argument("--against")
    a = ap.parse_args()

    def embed(texts):
        head = {"content-type": "application/json", **({"authorization": f"Bearer {a.key}"} if a.key else {})}
        req = urllib.request.Request(a.url + "/v1/embeddings", json.dumps({"input": texts}).encode(), head)
        r = json.load(urllib.request.urlopen(req))
        return [d["embedding"] for d in r["data"]], r["usage"]["prompt_tokens"]

    docs = [d for _, d in PAIRS] + distractors(60)
    t0 = time.time()
    dv, n1 = embed(docs)
    t1 = time.time()
    qv, n2 = embed([INSTRUCT + q for q, _ in PAIRS])
    t2 = time.time()
    embed([INSTRUCT + PAIRS[0][0]])
    t3 = time.time()
    ranks, top = [], []
    for i, q in enumerate(qv):
        order = sorted(range(len(docs)), key=lambda j: -sum(x * y for x, y in zip(q, dv[j])))
        ranks.append(order.index(i) + 1)
        top.append(order[:5])
    n = len(ranks)
    print(f"{n} queries, {len(docs)} passages: recall@1 {sum(r == 1 for r in ranks)}/{n}, "
          f"recall@3 {sum(r <= 3 for r in ranks)}/{n}, recall@5 {sum(r <= 5 for r in ranks)}/{n}, "
          f"MRR {sum(1 / r for r in ranks) / n:.3f}")
    print(f"passages {n1 / (t1 - t0):.0f} tok/s, queries {n2 / (t2 - t1):.0f} tok/s, one query {1e3 * (t3 - t2):.0f} ms")
    if a.save:
        json.dump(top, open(a.save, "w"))
    if a.against:
        other = json.load(open(a.against))
        same = sum(len(set(x) & set(y)) for x, y in zip(top, other)) / (5 * n)
        print(f"top-5 shared with {pathlib.Path(a.against).name}: {same:.0%}, "
              f"same first {sum(x[0] == y[0] for x, y in zip(top, other))}/{n}")


main()
