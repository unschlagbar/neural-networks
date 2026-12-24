# AGI-Rezept

Dec 20, 2026 · @Unschlagbar

## Grundprinzipien

Eine multimodale AGI, die komplett rekurrent arbeitet und nie quadratisch mit der Historie wächst. Vorbild ist der Mensch: Er merkt sich Bedeutungen, nicht Wortlaute, und schaut bei Bedarf gezielt nach.

- **Voll rekurrent:** fester Zustand statt voller Historie, kein quadratischer Aufwand.
- **Ein Schritt pro Wort:** Das Backbone tickt im Wort-Takt, egal ob Text oder Audio.
- **Text oder Audio, Sehen parallel:** Lesen und Hören konkurrieren um denselben Sprachkanal, Sehen läuft immer nebenher.
- **Aktives Sehen:** Das Modell entscheidet selbst, wann, welches Bild und worauf es genauer schaut.
- **Alles selbstgemacht:** keine vortrainierten Fremd-Encoder, damit jede Komponente von Anfang an für dieses System lernt.

## Text-Pfad (getestet)

Getestet und mindestens so gut wie BPE.

1. **Encoder auf Byte-Ebene:** Wortgrenzen nach festen Regeln (Leerzeichen, Code-Regeln). Pro Wort entsteht ein Vektor.
2. **Backbone (RNN):** bekommt einen Wort-Vektor pro Schritt und gibt eine Vorhersage aus.
3. **Byte-Decoder:** nutzt die Vorhersage als ersten Zeitschritt, schreibt Byte für Byte bis zum Stopp-Token.
4. **Reset:** Encoder und Decoder werden nach jedem Wort zurückgesetzt.

## Audio-Pfad

Der Audio-Eingang ist getestet und funktioniert, die Audio-Ausgabe ist geplant.

- **Encoder:** aktiv, wenn statt Text Audio kommt. Ein Wortgrenzen-Head sorgt dafür, dass das Backbone denselben Wort-Takt wie bei Text bekommt.
- **Training des Encoders:** CTC als Hilfs-Loss. Dazu werden einzelne Wörter im Text durch Audio ersetzt, und das Modell soll weiter generieren, als wäre es Text. Die Wortgrenzen wurden mit einem vortrainierten Wortgrenzen-Modell mittrainiert.
- **Speech Decoder (geplant):** Streaming-RNN im Audio-Takt, nie resettet, vom jeweils neuesten Backbone-Output konditioniert. Continuous statt diskreter Tokens, mit Flow-Matching- oder Diffusion-Head pro Frame und Vocoder. Meldet “Wort fertig gesprochen” und taktet so den Backbone. Training auf vielen sauberen Sprechern, dann Fine-Tuning auf eine Zielstimme.

**Full Duplex**

Hören läuft immer, auch während das Modell spricht. Audio hat Vorrang vor Text: Text ist eine Warteschlange und wird pausiert, nicht verworfen.

- **Echo Cancellation:** Die eigene Stimme wird vor dem Audio Encoder herausgefiltert. Das Referenzsignal ist bekannt, also nichts Gelerntes.
- **Inner Monologue:** Jedes tatsächlich ausgesprochene Wort geht als Text über den Text-Encoder zurück in den Backbone, genau in dem Moment, in dem der Speech Decoder “Wort fertig” meldet. So weiß das Modell, was und bis wohin es gesprochen hat (Vorbild: Moshi).
- **Source Tag pro Schritt:** gelesener Text, gehörte Sprache oder eigene Ausgabe.
- **Ströme nach Zeit sortiert:** eigene Wörter und Nutzerwörter werden in zeitlicher Reihenfolge eingespeist.
- **Unterbrechung entscheidet der Backbone:** Silence (zuhören), weiterreden (z. B. bei “mhm”) oder direkt auf die Unterbrechung eingehen. Kein hartes Stoppen durch das System.
- **Sicherheitsnetz:** einfache Regel außerhalb des Modells, z. B. leiser werden, wenn der Nutzer länger als eine Sekunde spricht.
- **Trainingsdaten:** synthetisch gemischte Ströme mit Unterbrechungen, Backchannels und Wiederaufnahme des Textes.

**Ambient Audio** (Geräusche, Musik) läuft nicht durch den Speech-Pfad, sondern parallel wie Vision.

## Vision-Pfad und Bildgedächtnis

Ein einziger, rekurrenter Bild-Encoder, gesteuert vom Backbone, plus ein Bild-Cache mit fester Größe.

**Der Bild-Encoder (“visueller Kortex”)**

- **Eingaben:** aktueller Frame, Query und Gate vom Backbone.
- **Eigener Takt:** läuft im Kamera-Takt, fasst mehrere Frames pro Backbone-Schritt zusammen. Bewegung steckt so im Zustand.
- **Ausgabe:** ein Vektor pro Backbone-Schritt. Immer mindestens die grobe Zusammenfassung (Gist), bei offenem Gate zusätzlich Details zur Query.
- **Fokus ohne Blindheit:** Genaues Hinschauen bezieht sich auf die laufende Szene, nicht auf ein eingefrorenes Bild. Der Encoder kann bei plötzlichen Ereignissen Alarm schlagen.
- **Kein manueller Zoom:** Was die Query bedeutet, lernt der Encoder selbst. Hauptsache der Loss sinkt.

**Bilder entdecken**

- **Bild im Text:** bekommt an seiner Position einen eigenen Wort-Schritt, Eingabe ist der Gist plus Bild-Merkmal.
- **Kamera:** Der Gist läuft bei jedem Schritt parallel zum Text oder Audio ins Backbone.

**Bild-Cache (z. B. 10 Plätze)**

- Pro Bild: Gist als Schlüssel plus Zeitstempel, Feature-Cache als Inhalt. Konstanter Speicher.
- **Auswahl:** Softmax-Attention der Auswahl-Query über die Schlüssel. Findet Bilder nach Inhalt oder Zeit (“das erste Bild”).
- **Rauswerfen:** lange nicht genutzt und genug neue Bilder. Nutzungsmaß = Attention-Gewichte.
- **Bildgedächtnis als RNN (Kandidat KronLSTM):** Rausgeworfene Bilder werden als Zusammenfassung in eine Matrix-Memory geschrieben und verblassen statt zu verschwinden. Der Kronecker Delta Rule korrigiert nur die Verknüpfung von Key und Value, neue Bilder überschreiben alte also kaum.

**Wann schauen: Gate**

- Gate g zwischen 0 und 1 skaliert den Blick, Strafe λ · g pro Schritt.
- Training weich, später hart per Straight-Through oder Gumbel-Softmax.

## Ausgabekanäle und Aktionen

Der Modalitäts-Head wählt pro Ausgabe einen von drei Kanälen.

- **Text:** über den Byte-Decoder, für den Nutzer sichtbar.
- **Audio:** über den geplanten Audio-Decoder.
- **Aktion:** Der Byte-Decoder schreibt einen Befehl, etwa `lade bild_3.png`. Das System führt ihn aus, der Nutzer sieht ihn nicht. Später erweiterbar auf Websuche oder Dateien.

**Bild zurückholen:** Jedes Bild bekommt beim Ankommen eine Adresse (Pfad, URL oder kurze ID), die als kurzer Text mit eingespeist wird. So kann das Modell sie erinnern und per Aktion laden.

**Training der Aktion:** nicht differenzierbar. Zuerst überwacht mit synthetischen Beispielen, später RL mit Belohnung für richtige Antworten minus Aktionskosten.

## Trainingsrezept Vision

Vier Stufen, alles selbst trainiert. Klein anfangen: niedrige Auflösung, kurze Clips, abgeschnittene Backpropagation über etwa 8 bis 16 Frames.

1. **Selbstüberwacht auf Video:** Der Encoder sagt die Repräsentation des nächsten Frames vorher, nicht die Pixel (wie V-JEPA). Lernt Bewegung ohne Labels.
2. **Anbindung ans Backbone:** Ersetzungs-Trick wie beim Audio. Ein Wort wird durch ein Bild davon ersetzt, das Modell generiert weiter. Dazu Bildbeschreibungen. Ein Einzelbild ist ein Video der Länge 1. Backbone dabei eingefroren.
3. **Query-Aufgaben:** Texterkennung im Bild (OCR, das CTC-Gegenstück), Detailfragen, Zählen, Grounding mit Bounding Boxes (z. B. RefCOCO).
4. **Dynamik und Gedächtnis:** “Was passiert als Nächstes?”, Veränderungen erkennen, Reaktion auf plötzliche Ereignisse, Bilder vergleichen, rausgeflogene Bilder laden, bedeutungslose Bilder ignorieren. Hier kommt die Blick-Strafe dazu, und das Backbone wird aufgetaut.

**Daten, die Mehrfach-Blicke erzwingen:** z. B. Bild, dann langer Text, dann eine Detailfrage zum Bild. Sonst lernt das Modell, die Query zu ignorieren.

**Compute sparen:** Wo möglich Features vorab berechnen und auf der Platte cachen.

## World-Modell (Vorstellung)

Ein World-Modell sagt vorher, wie sich die Welt verändert, vor allem als Folge eigener Aktionen. 3D-Verständnis, Objektpermanenz und Physik ergeben sich daraus.

- **Eigener Vorhersage-Decoder** am Vision-Encoder. Wahrnehmung und Vorstellung bleiben getrennt, damit Vorhersagen nie die echte Zeit überholen.
- **Vorhersage im Latent-Raum, nicht in Pixeln:** vorhergesagte Repräsentation gegen die echte Encoder-Repräsentation, sobald der Frame tatsächlich ankommt (JEPA-Stil, ohne Labels).
- **Stop-Gradient** vom Vorhersage-Decoder in den Encoder-Zustand, damit die Vorstellung die Wahrnehmung nicht verfälscht.
- **Aktionsabhängig:** Eingabe sind Zustand, geplante Aktion und Zeithorizont.
- **Abfrage durch das Backbone:** “Was passiert, wenn ich X tue?” Das Ergebnis kommt als zusätzliche Eingabe, ohne den echten Zustand zu überschreiben.
- **Vorbilder:** Dreamer, Genie, V-JEPA 2-AC.

## Neugier

Eine eingebaute Belohnung dafür, Dinge zu lernen, die das Modell noch nicht gut vorhersagt.

- **Zutat:** das World-Modell als Vorhersager.
- **Belohnung = Lernfortschritt**, also sinkender Vorhersagefehler, nicht der Fehler selbst. Sonst starrt das Modell auf Rauschen (Noisy-TV-Problem).
- **Günstiger Start:** Neugier zuerst nur für das Hinschauen. Blicke werden belohnt, die die Unsicherheit über das Bild senken. Passt direkt zum Gate, braucht keine Umgebung.

## Denken ohne Text

Keine Gedankenkette in Text. Bei einem Denkschritt geht der Ausgabe-Vektor des Backbones direkt als nächste Eingabe zurück, ohne Dekodierung zu einem Wort.

- **Training schrittweise:** zuerst normales Denken in Text, dann Denk-Wörter nach und nach durch stille Schritte ersetzen (Coconut, Meta 2024).

## Schweigen und Schleifen-Bremse

Ziel: Zwei Modelle bedanken sich nie endlos gegenseitig.

- **Schweigen als Ausgabe** im Modalitäts-Head, mit Trainingsdaten, in denen Schweigen richtig ist (z. B. Gespräch ist zu Ende).
- **Kosten pro Ausgabe**, analog zur Blick-Strafe.
- **Harte Grenze außerhalb des Modells**, z. B. ein Budget pro Stunde, als Sicherheitsnetz.

## Offene Fragen und Risiken

- [ ] Strafe λ für das Gate festlegen: fest oder an ein Budget angepasst?
- [ ] Denkschritte ohne Wort erlauben, damit das Modell mehrmals hinschauen kann?
- [ ] Audio-Decoder bauen und testen.
- [ ] Trägt ein Wort-Vektor seltene Namen und Code-Bezeichner vollständig?

**Risiken:**

- **Query-Kollaps:** Ist eine Aufgabe mit einem Blick lösbar, ignoriert das Modell die Query.
- **Schwache Gradienten** über viele rekurrente Schritte: Zwischen-Losses und kurze Sequenzen zu Beginn.
- **Rekurrentes Video-Training** ist teuer und instabil.
- **Probing** zur Kontrolle: lineare Klassifikatoren auf dem Zustand zeigen, was das Modell vergisst und ob das Gate im richtigen Moment aufgeht.

**Verwandte Arbeiten zum Nachlesen:** Recurrent Models of Visual Attention (Mnih et al., 2014), DRAW (Gregor et al., 2015), Adaptive Computation Time (Graves, 2016), Differentiable Neural Computer, DeltaNet, KronLSTM, Mamba, RWKV, xLSTM, Perceiver, V-JEPA.
