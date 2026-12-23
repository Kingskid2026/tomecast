# Spoken-text check (listen-back)

Status: built for voices that ask for it ([#65](https://github.com/Kingskid2026/tomecast/pull/65)), and on for the premium voice (Ming, [#11](https://github.com/Kingskid2026/tomecast/issues/11)) since [#62](https://github.com/Kingskid2026/tomecast/pull/62). Kokoro doesn't ask for it. This is point 5 of "Core guarantee" in [architecture.md](architecture.md). The code:

- `src/tomecast/spoken_check.py`: comparing the words, the skip rule, the retry plan.
- `src/tomecast/listen_back.py`: the check during a conversion, the Kokoro fallback and the note.
- `src/tomecast/engines/recogniser.py`: the speech recogniser, an audio.cpp server on the CPU.

## Why Ming needs it

Ming-3.0-tts sometimes skips a few words in the middle of a chunk: *"it occurred to her that she ought to have wondered"* comes out as *"it occurred to have wondered"*. On the earlier test runs it lost about 1–2% of words, in 3–15% of chunks, at every setting tried (guidance, seed, threads, build). The audio has a normal length, level and ending, so `audio_problem` passed every one of them. The only way to see a skip is to listen: transcribe the chunk and compare the words.

Kokoro doesn't ask for this: it doesn't skip runs of words as Ming does. It may swallow a short word now and then, nearly always *I* (see "One missing word", below).

## Which recogniser

**Chosen: Moonshine Streaming Tiny (Q8_0, 60 MB, MIT), on the CPU, 2 threads, run by the audio.cpp engine Tomecast already ships.** Pinned as `RECOGNISER` in `manifest.py`: `Moonshine-Streaming-GGUF/moonshine-streaming-tiny-q8_0.gguf` from [`audio-cpp/audio.cpp-gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf) at revision `d10b30545a7488e023baf7e34833c26a431734d7`, 60,409,088 bytes, SHA-256 `0f795f14924dbfe40d2ee0e220382c9b23cd9e89064c6ffb97e236d81f1d7020`.

It caught every skip, deliberate or Ming's own, as every candidate did. On the November set it caught all 86 real skips and the others 85, but a gap of one is within the noise of those labels: they come partly from Moonshine Small, Tiny's bigger sibling (see "How it was measured"). So accuracy doesn't pick it; speed, size and licence do. It is as fast as the fastest (about 95× real time on 4 threads, 66× on 2), and the smallest in memory (185 MB) of the ones that are. It needs no new engine and no attribution. Its cost is a few more false alarms than Cohere Transcribe 2 Nano: about 1 clean Ming chunk in 100 (6 of 818 clean chunks in all), each costing a regenerate. Cohere Nano had 1 in 818, but takes 8× the CPU, 5× the memory and a 544 MB download; it is the alternative if false alarms turn out to matter on more books.

### Measured on audio.cpp 0.9.8 (14–15 December)

Two sets, the same for every recogniser (see "How it was measured"):

- **Deliberate skips:** 125 chunks of *The Gift of the Magi* (public domain), as Tomecast chunks it, each voiced as written ("full") and with words cut from the text sent to the voice ("short"): 2, 3 or 4–5 words from the middle, the last 2–3 words, or 1 word, 25 of each. Voiced by Ming (UK_George and US_Emma, seed 42) and by Kokoro (af_heart and bm_george): 500 chunks, 41 minutes. The check is given the text as written, so a short chunk is a skip. Ming also skipped words on its own in 12 of its 125 full chunks; those count as skips too.
- **The November set:** the 376 real Ming and Kokoro chunks of *Alice* chapter I, 86 with real skips (labels below).

| Recogniser (Q8_0) | Licence | Download | Deliberate skips (2+ words, or the end) | Ming's own skips | Nov. real skips | False alarms: new Ming · new Kokoro · Nov. | CPU per second of audio, 4 / 2 threads | Speed, 4 / 2 threads | Peak memory |
|---|---|---|---|---|---|---|---|---|---|
| **Moonshine Streaming Tiny** | **MIT** | **60 MB** | **200/200** | **12/12** | **86/86** | **2/113 · 2/125 · 2/290** | **39 / 29 ms** | **95× / 66×** | **185 MB** |
| Citrinet | CC-BY-4.0 | 41 MB | 200/200 | 12/12 | 85/86 | 2/113 · 2/125 · 2/290 | 39 / 30 ms | 100× / 63× | 253 MB |
| NeMo Conformer-CTC Small | CC-BY-4.0 | 85 MB, no official GGUF (converted here) | 200/200 | 12/12 | 85/86 | 3/113 · 0/125 · 3/290 | 41 ms | 96× | 716 MB |
| IBM Granite Speech 5.0 470M TurboCTC | Apache-2.0 | 505 MB | 200/200 | 12/12 | 85/86 | 3/113 · 5/125 · 2/290 | 145 / 148 ms | 27× / 13× | 777 MB |
| Cohere Transcribe 2 Nano (`cohere_asr2`) | Apache-2.0 | 544 MB | 200/200 | 12/12 | 85/86 | 0/113 · 0/125 · 1/290 | 313 / 189 ms | 12× / 10× | 932 MB |
| Moonshine Streaming Small (new set only) | MIT | 301 MB | 200/200 | 12/12 | (Nov.: 86/86) | 2/113 · 2/125 · – | 235 ms | 17× | 443 MB |
| Parakeet TDT 0.6B v3 (every third chunk of the new set) | CC-BY-4.0 | 916 MB | 66/66 | 4/4 | (Nov.: 86/86) | 0/38 · 0/42 · – | 248 ms | 15× | 3.0 GB |

- **Single words** cut from the text were flagged only now and then by the rule of that time, which let one missing word pass (Moonshine Tiny: 6 of 25 for Ming, 2 of 25 for Kokoro). The rule fails any missing word now ("One missing word", below).
- **Thread count doesn't change what is heard:** every recogniser wrote the same transcripts at 2 and 4 threads. Two threads use less CPU per second of audio, and Moonshine Tiny at 2 threads still takes about 0.08 s for a 5-second chunk.
- **The false alarms are words a recogniser hears differently** (Moonshine Tiny: *your hot* for *yer hat*, *red* for *read: "Mme.*, *out of* for *down a*, *exocult* for *a waistcoat*). On the November set its two were one voice and seed each; the same text with other voices and seeds passed, so a new seed should clear them. One that never clears ends with Kokoro reading that chunk, and the user is told.
- **The one November skip the others missed** is Ming slurring *sitting by her sister* (US_James): on 0.9.8 only Moonshine Tiny still hears it as wrong (*sitting my vress sister*), and the November labels, read by hand, count it as a skip. Ming slurred those words rather than dropping them, so calling it a skip is a judgement, and this one chunk is the whole gap between the top rows.
- **Licences:** all allowed (no GPL, AGPL or non-commercial terms). CC-BY-4.0 models (Citrinet, Conformer-CTC, Parakeet) would need an attribution line in `THIRD_PARTY.md`; Moonshine (MIT) is listed there too. Niagara (also in audio.cpp, English) was ruled out: Applied Brain Research's own licence. NeMo Conformer-CTC has no official GGUF, so Tomecast would have to host a converted file.
- **Upstream's 0.9.8 Linux binary** (`audio-v0.9.8-bin-ubuntu-x64-vulkan`, not the `-portable` one) crashes with an illegal instruction (`ggml_vec_dot_f16`) on this laptop's AMD Ryzen AI CPU when Moonshine or Cohere run on its CPU backend: it was built for a newer instruction set. The `-portable` build picks the CPU's own code at run time and works; these numbers come from it. Tomecast's own builds target any CPU with AVX2, and the integration test ran Moonshine Tiny on Tomecast's 0.9.4 build (`audiocpp-v0.9.4-tc1`).
- **Moonshine Streaming is English-only**, so a book in another language is refused for a voice that needs the check (see "Not done yet").

### The first comparison (audio.cpp 0.9.4, 10 November)

On the November set only, 4 CPU threads, a laptop loaded to a load average of 20–50 (so slower than above):

| Option | Licence | Download | CPU speed (wall / 4 free cores) | Peak memory | Skips caught / false alarms | Packaging |
|---|---|---|---|---|---|---|
| audio.cpp + Moonshine Streaming Tiny Q8_0 | Apache-2.0; MIT | 60 MB | 30.6× / 40.9× | 189 MB | 86/86 · 2/290 | One GGUF, same `audiocpp_server` |
| audio.cpp + Moonshine Streaming Small Q8_0 | Apache-2.0; MIT | 301 MB | 7.7× / 9.7× | 430 MB | 86/86 · 0/290 | Same |
| audio.cpp + Canary 180M Flash Q8_0 | Apache-2.0; CC-BY-4.0 | 249 MB | 4.1× / 5.9× | 467 MB | 83/86 · 0/290 | Same |
| audio.cpp + Parakeet TDT 0.6B v3 Q8_0 | Apache-2.0; CC-BY-4.0 | 916 MB | 4.1× / 5.9× | 2.98 GB | 86/86 · 1/290 | Same |
| whisper.cpp v1.9.5 + Whisper base.en Q8_0 | MIT; MIT | 82 MB + a second engine | 1.4× / 2.6× | – | 3/3 · 0/57 (60 chunks) | A second C++ engine to build, pin and self-check |
| sherpa-onnx 2.0.1 + Parakeet TDT 0.6B v3 int8 | Apache-2.0; CC-BY-4.0 | 671 MB + a 4 MB wheel + 43 MB core | 4.4× (60 chunks) / – | 1.25 GB | 3/3 · 0/57 (60 chunks) | A PyPI dependency plus four ONNX files |

Whisper is slow on short chunks because it always encodes a 30-second window. Canary's decoder writes the most likely English, the wrong instinct here: it "heard" *sitting by her sister* where Ming had slurred it, and missed 3 skips.

## Comparing the words

`compare(expected_text, heard_text, prepare_heard=..., respellings=...)` in `spoken_check.py`:

1. **Normalise both sides the same way** (`spoken_words`): lowercase, accents removed (*Namárië* = *namarie*), *ß*, *æ*, *ø* and friends spelled out, apostrophes dropped (*Alice's* = *alices*), and hyphens, dashes and slashes split words (*daisy-chain* = *daisy chain*). Dotted initialisms are one word (*U.S.A.* = *USA*, *p.m.* = *pm*).
2. **Numbers and abbreviations.** The chunk's text has already been through text prep, so its numbers are words. Recognisers write digits ("1865", "$5.50"), so the transcript goes through **the same text prep** (`TextPrep.for_language(lang).body`) first. That isn't enough on its own, because recognisers also write forms text prep never sees ("315 pm", "3.15 PM", "E.g.", "kilograms" for "kg"). So both sides then get the same short forms (*pee em*, *p.m.* and *PM* are all *pm*; *eh em*, *a.m.* and *AM* are all *am*, and *eh dee* and *AD* are *ad*; *for example* and *e.g.* are *eg*; *Doctor* and *Dr* are *dr*; units), and a gap where **both sides are only numbers** passes only when they are **the same number by value**, read with the numbers around the gap (*three fifteen* and *three hundred fifteen*, *two point five* and *two and a half*, *eighteen sixty-five* and *one thousand eight hundred and sixty-five*). Each side is read in every way a voice or a recogniser may say it: cardinal with or without *and*, year or clock style (*nineteen oh five*, *twelve oh five* and *12.05*), digit by digit, *point* decimals, *and a half* or *three quarters*, and digits with thousands commas. So *eighteen* heard for *one thousand eight hundred sixty-five* fails: before, any two stretches of numbers counted as the same, and that hid the skip. A number with words missing (*nineteen sixty-five* heard as *nineteen*) fails too, and so does **one** lost word that changes a number the rest of which was heard (*one thousand miles* heard as *one miles*, *ten million* as *10*). An *and* left out inside a number that is still the same number loses nothing: *two hundred and five* is written *205*. A whole number written in words is never split in two to match: *two thousand three hundred fifty-eight* heard as *two thousand three fifty-eight* has lost *hundred* (it isn't *two thousand* plus a clock-style *three fifty-eight*). A clock or year reading of the whole number still counts (*four fifty* for *four hundred fifty*). A *point* or *oh* left out from between the words of a number changes it too (*ten oh six* heard as *ten six*, *two point five* as *two five*). Digits after a decimal point must match as said: *eighty-five point zero* heard as *85* has lost two words, though the value is the same; it isn't a changed number, so a single lost *zero* (*5.50* heard as *5.5*) is one lost word, not a cut. A one-word number misheard as another (*fifteen* as *fifty*) still passes, like any misheard word. Money said in full but written short by the recogniser (*five dollars and fifty cents* as *five fifty*) would still be a false alarm. Text prep can also change a transcript the voice's text was never changed by: a chunk sent as `V` (a letter, kept as written) is heard as *V.*, which text prep reads as a lone numeral, *five.* So when the prepared transcript loses any words, the transcript as heard is compared too, and the closer of the two counts. A word heard just as it was written was spoken. Its digits are compared by value too, so *nineteen sixty-five* heard as *19* still loses *sixty-five*.
3. **Align** with a minimum-edit (Levenshtein) table over words, not difflib's longest-block heuristic. Walking back from the end it keeps matches with the later copy of a repeated word, so a skip that jumps between two copies is reported where the jump began. Two words match when they're equal, or (both four letters or more, of similar length) at least 75% alike: *Lothlorien* and *Lothlorian*.
4. **Gaps.** Every run of the chunk's words that didn't match is a gap, with what was heard in its place. Among the cheapest alignments, the one with the most matches and then the **fewest gaps** is taken, so a repeated word can't cut a skip into small ones: *to look forward to, to watch* heard as *to look forward to* is one gap of two words, not two gaps of one either side of a *to*. A gap's **lost words are net**: expected words minus heard words. A gap loses nothing when it is only a **join or split** of the same letters (*daisy chain* heard as *daisychain*, *down stairs* as *downstairs*, at most one letter in ten different), or the same number on both sides (see point 2). The join check is tight on purpose: *downstairs as I* heard as *down stairs* is two missing words, not a join. A word that only nearly matches is joined with the gap beside it when the letters fit: *to-morrow* heard as *tomorrow* (*morrow* alone is close enough to *tomorrow* to match, which left *to* looking lost), *all ways* as *always*, *re-marriage* as *remarriage*. A misheard name (one word heard as one other word) loses nothing; *to her that she ought* heard as nothing loses five. A **negation** (*not*, *no*, *never*, *didn't*…) is lost unless some negation was heard in its place, so *I didn't love him* heard as *I did love him* loses a word.
5. **Names and respellings.** A name the user respelled in the Names step is sent to the voice as the respelling (*noo zee-lund*) but written by the recogniser as the name (*New Zealand*). `respellings` takes the spoken sides of the book's pronunciation lists: those words count as heard when **anything** was heard in their place, and are lost in full when nothing was.
6. **Sentences.** The chunk's text is split into sentences (the chunker's own `split_sentences`). A sentence none of whose words was heard, with nothing that sounds like it in its place, is a **missing sentence**, however short (*Stop!*, a final *Never.*). *Yes.* heard as *Yeah.* is misheard, not missing.
7. **Other scripts.** Only Latin-script words can be compared. A word in another script inside English text (*λόγος*) must be heard as *something*. Text where such words aren't outnumbered by Latin ones (Russian, Chinese, Greek, Hindi…) raises `UncheckableTextError` before anything is voiced: the check never passes it by default. In a book, **Kokoro reads such a chunk** straight away, and the note says so: one line of Greek or Hebrew doesn't keep the premium voice from a whole English book (*Moby-Dick* has 2 such pieces in 11,956). A book is refused before anything is voiced only when more than one piece in five is like that (`listen_back.MAX_UNCHECKABLE`), when its language isn't one the recogniser hears, or when there is no Kokoro to hand the piece to (`on_unfixable="stop"`). The message says that a standard voice can make the book. A chunk that can be checked whole but holds a short quote in another script is never split so that the quote stands alone (see "Regenerating" below).

**Words heard that nobody wrote** count only where they can't be the recogniser's own slip:

- any word **after the last written one**, when that one was heard. Ming, given a piece that stops mid-phrase, sometimes makes up the next word: *scenes from the life of the* comes out as *…the life of the pies*. In 3,693 transcripts of Ming, 13 had a word past the end, and all 13 pieces stopped mid-sentence.
- a **burst of three or more** anywhere, heard for nothing or for far fewer letters (*Total* heard as *Total. Jode. Jode. Jade.*).

One or two extra words in the middle never count: the recogniser often splits a word it doesn't know (*Simonetto* as *some a neto*, *Savonarola's* as *save in a role as*, *flowerlike* as *flower like*). A mark that may be read out (*√*, *™*, *\* \* \**) allows three words more for each.

## What counts as a skip

**Any missing word fails the audio** (`SkipRule.failed`), and so do made-up words (above). What happens next depends on how much is missing. `SkipRule.skipped` says it is **more than a word** when

- **nothing at all was heard** (always, whatever the settings), or
- a **whole sentence** wasn't heard, however short, or
- a number **lost a word and so changed value**, though the rest of it was heard (*one thousand miles* heard as *one miles*, `cut_numbers`), or
- one gap **lost 2 or more words**, or
- the piece lost **3 or more words** in all (single words adding up), or
- **2 or more written words in a row were heard as something else entirely** (Ming slurring *sitting by her* into *Sidemiver's*: Moonshine heard three other words, so nothing is "lost" by count, but the words weren't said).

### One missing word (changed 22 December)

One missing word used to pass, as the recogniser's own noise. That was wrong for Ming. The November labels were made with the old rule, so they couldn't show it, but whole books do. In *The Yellow Wallpaper* and three chapters of *The Picture of Dorian Gray* (about 1,290 pieces, UK_George, RTX 3090), 7 pieces that passed had left out one word and one had left out two: *keeps her so [still]*, *for our [child's] sake*, *candlelight, [lamplight]*, *[Oh], please don't*. A second recogniser (Whisper base) heard the same words missing. Nothing was said about any of it.

Nothing in a transcript tells such a word from the recogniser's slip, so it is never passed. It is tried again, and **a new seed usually brings it back**, more often than for a bigger skip:

| First try | Pieces | Fixed by a new seed | Fixed by splitting | Read by Kokoro |
|---|---|---|---|---|
| No more than one word wrong (passed before) | 26 | 21 | 2 | 3 |
| More than a word gone (nearly all failed before too) | 194 | 83 | 100 | 11 |

That is every piece whose first try failed in 2,646 (22 December, seed 42, audio.cpp 0.9.8-tc2, Vulkan, RTX 3090): *The Yellow Wallpaper* made whole, and the failing pieces of three chapters of *Dorian Gray*, two of *Sherlock Holmes* and *The Gift of the Magi* voiced again.

- **Kokoro reads 14 pieces, against 11 with the old rule**: 1 in 190. That is low enough that a piece Ming can't finish is always handed over, never kept with a word missing. The three new ones are short lines Ming left the same word out of four times: *"What, then?"*, *"Oh! you have seen inside, then?"*, *"You saw the ventilator, too?"*. (By book: 1 of 399 in *The Yellow Wallpaper*, 5 of 888 in *Dorian Gray*, 7 of 1,231 in *Holmes*, 1 of 128 in the *Magi*. The old rule: 1, 5, 4 and 1.)
- **It costs about 2% more voicing**: 52 more tries for those 26 pieces.

**Kokoro isn't listened to**, and this rule would fail it more often: Moonshine missed one word in 3.7% (85 of 2,309) of the Kokoro pieces that passed before, nearly always *I*. That may not be the recogniser's noise. Whisper base missed the same *I* in most of the 16 sentences tried again with af_heart, and in about 5 of 16 with bm_george, so Kokoro may really swallow it. That is a separate question, not answered yet.

### Measured accuracy (the November set)

The 0.9.8 results, with deliberate skips, are under "Which recogniser". The November set: 376 chunks (352 Ming, 24 Kokoro); 86 Ming chunks skipped words (labels: see "How it was measured"). **None of the 86 was flagged by `audio_problem`.**

| Recogniser | Skips caught | False alarms on good chunks | Kokoro chunks flagged |
|---|---|---|---|
| **Moonshine Tiny** (audio.cpp) | **86 of 86** | **2 of 290** | 0 of 24 |
| Moonshine Small (audio.cpp) | 86 of 86 | 0 of 290 | 0 of 24 |
| Parakeet TDT 0.6B v3 (audio.cpp, CPU; the GPU run of 10 Nov gives the same) | 86 of 86 | 1 of 290 | 0 of 24 |
| Canary 180M Flash (audio.cpp) | 83 of 86 | 0 of 290 | 0 of 24 |
| Whisper base.en (whisper.cpp), 60 fresh chunks only | 3 of 3 | 0 of 57 | – |
| Parakeet int8 (sherpa-onnx), 60 fresh chunks only | 3 of 3 | 0 of 57 | – |

Parakeet's, Canary's and Moonshine Small's rows agree with labels they helped make. Moonshine Tiny didn't help make them, but its bigger sibling Moonshine Small did, so its row isn't a fully independent check either: a difference of one skip between rows is within the labels' noise. Only the deliberate-skip set has labels known to be right, and there every candidate caught every skip. A false alarm costs one regenerate of that chunk; a miss would ship missing words, so the rule leans toward flagging.

The disagreements, read by hand:

- *"…a rabbit with either a waistcoat-pocket…"* (UK_Charlotte, seed 7): every recogniser heard a non-word for *waistcoat* (Parakeet *exicopat*, Moonshine Small *hexacult*, Moonshine Tiny *exocult*, Canary *rexicut*). Ming mispronounced the word but didn't skip anything; Parakeet and Moonshine Tiny flag it because *a* got absorbed into the non-word. A false alarm by the labels, but a regenerate wouldn't hurt.
- *"…falling down a very deep well"* (US_James, guidance 4): Moonshine Tiny alone heard *out of* for *down a*. A real false alarm; it costs one regenerate.
- *"…sitting by her sister…"* (US_James, three settings): Ming slurred it (Parakeet *Sidemiver's*, Moonshine *Sid and Myver's*), and Canary, whose decoder writes the most likely English, heard *sitting by her sister* or lost only single words. Canary's three misses.

**What the measurement doesn't cover.** These chunks are all from *Alice* chapter I: almost no numbers, times, money or abbreviations, one one-word sentence, and few names. The rules for those (numbers, short forms, missing sentences, respellings, other scripts) were added after review and are covered by unit tests only; re-scoring the same 376 transcripts with them gave exactly the results above. Comparing numbers by value was checked on real audio too: Kokoro read 36 number-heavy sentences (years, money, decimals, times, ordinals, a phone number) and Moonshine Streaming Tiny, which writes digits, heard them all as the same numbers; 7 readings with part of a number left out all failed, where 3 of them passed before. Re-scoring 3,507 saved transcripts (this set with all three recognisers, the 2026-12-15 Ming runs and the 2026-12-20 GPU run) failed no more pieces than before. Before Ming ships, a few chapters with dialogue, numbers and invented names should be voiced and scored the same way. A known false-alarm risk: a two-word name the recogniser always writes as two other words (*Minas Tirith* as *Meena's tears*) fails every retry. Adding the name to the pronunciation list fixes it, and so would the Kokoro fallback below.

On the same chunks the old scoring script (`score.py`, net dropped words ≥ 2 from difflib) found the same 86, plus one false alarm on Kokoro (*I shall* heard as *she'll* and *down stairs* as *downstairs*), which the letter check here removes.

## Regenerating, and failing loudly

What the earlier Ming runs say about fixing a skip (same 4 voices, *Alice* chapter I):

| Retry | Effect on chunks that skipped |
|---|---|
| Same text, new seed | Fixes about **1 in 4**. Of 21 voice-and-chunk pairs that skipped with seed 42 or 7, 12 skipped with both. |
| guidance 3 or 4, sigma 0 | **No help**: 12–13 of 20 failing chunks still skipped, against 12 of 20 at the defaults. |
| Same text cut into pieces of ≤ 80 characters | Fixes **11 of 12**: 1 of 20 chunks still lost words (3 words in all), against 12 of 20 (49 words). |

Skips depend on the text, so a new seed rarely helps, while the same words cut into smaller pieces almost always come out whole. (Splitting *every* chunk up front isn't a cure: on fresh text, 80-character pieces still lost 24 words against 29. Only re-cutting the chunk that failed works.)

`speak_checked(chunk_id, text, synthesize, listener, seed=…, plan=RetryPlan())`:

1. Voice the chunk and check it. Most chunks stop here.
2. **One new seed** (`RetryPlan.reseeds = 1`) for the whole chunk, which keeps the sentence's rhythm in one piece. While the best try so far lost no more than a word (or only added some), **up to three new seeds** (`word_reseeds = 3`), ending at once on a clean one.
3. **Split at 80 characters** with `chunking.split_long` (the same splitter as chunking: commas and semicolons first, and no text can be lost), and check each piece on its own the same way, each with its own seeds. The retry's cuts differ from the book's own in one way (`whole_phrases=True`): never at a space right after an article, a preposition or a conjunction when an earlier space will do, because Ming may make up the word that should follow (*the life of the pies*, *mocked the malt*). The book's own chunks are cut as before, or every chunk's ID would change and saved audio would be lost.
4. A piece that still fails is **split again at 40 characters**.
5. If a piece at the smallest size still loses any word, it's **unfixable**. So is a piece whose split would leave text the check can't read on its own (a short quote in another script, split off from the English around it): it could never pass, so nothing smaller is tried. Either way, `speak_checked` builds a **`WordsSkippedError`** (the chunk ID, the failing text, the missing words, and how many times those words were voiced) and hands it to its `on_unfixable` strategy.

No seed is used twice for one chunk, and seeds stay in a signed 32-bit range. The pieces come back in reading order, for the existing join step to concatenate with its short gaps, and the chunk's file gets its final name only after all of it has passed, so resume keeps working.

**Reseed first, then split** (decided 2026-12-14). A reseed fixes 1 in 4 and keeps the chunk whole; going straight to 80 characters fixes 11 in 12 and would save about one synthesis per failing chunk (about 6% of Ming's time on a book where 10% of chunks fail). Keeping the chunk whole when it can be wins. `RetryPlan(reseeds=0)` is the other choice.

**When nothing fixes it** (`on_unfixable`, decided 2026-12-14): **Kokoro reads the chunk, and the user is told.**

- **Kokoro, the default:** `UseOtherVoice(kokoro, voice="Kokoro (bm_george)")` voices the whole chunk again with Kokoro, so the voice changes only at a sentence boundary. The voice is the Kokoro voice closest to the premium one (the engine's `fallback_voice`), at the same voice speed, on the CPU of the same engine build, resampled to the premium voice's sample rate. Kokoro is started only when a chunk needs it. Kokoro's audio goes through the length check, not the listener: Kokoro doesn't skip words, and a name the recogniser can never hear right would otherwise fail again. When the book is done, the command line prints a note and the window lists it with the other notes on the done screen: *"Kokoro (bm_george) read 2 pieces of text that the premium voice kept leaving words out of."* Pieces it read because the check can't read their script are counted too: *"…read 3 pieces of text: 2 that the premium voice kept leaving words out of, and 1 in another alphabet, which can't be checked for skipped words."* This matches what already happens when the graphics card fails under the premium voice: Kokoro finishes the book.
- **`stop`:** raise `WordsSkippedError` and stop the conversion. It's a `MissingAudioError`, so the command line and the window handle it like any chunk without usable audio: the message names the chunk and the missing words, and the audio made so far is kept. `listen_back.for_engine(..., on_unfixable="stop")` picks it.

## What it costs per book

For a 3-hour book (10,800 s of audio), on the 0.9.8 measurements above (load average 7–12 from other jobs).

**Listening, on the CPU:**

| Recogniser | 2 threads | 4 threads |
|---|---|---|
| **Moonshine Tiny** (chosen) | **2.7 min** (66×), 5 CPU-minutes | **1.9 min** (95×), 7 CPU-minutes |
| Granite 5.0 TurboCTC | 14 min (13×) | 6.7 min (27×) |
| Cohere Transcribe 2 Nano | 17 min (10×) | 15 min (12×) |
| Parakeet TDT 0.6B v3 | – | 12 min (15×) |

**Regenerating:** Ming skipped words in 10% of fresh chunks here (12 of 125, seed 42), as in November (5% on fresh text to 18% on the drop scan). At about 10%, the retry plan voices about 18% more audio in all (one reseed for every failing chunk, then pieces for the three in four the reseed doesn't fix). With Ming at 5.4× real time on the NVIDIA card (CUDA, 10 November: 34 minutes for this book), that is **about 6 more minutes**, plus listening to the retries. Chunks nothing fixes are read by Kokoro on the CPU, a few seconds each.

**With Ming on the graphics card,** the recogniser runs on the CPU, one chunk at a time after the voice (see "Not done yet" for listening beside it). At 2 threads it adds about 2.7 minutes to the book's 34. Listening beside the voice would hide even that, using about a seventh of two cores: worth doing, because Ming's own loop is host-bound and slows down when the CPU is busy (about 15% on CUDA under heavy load, in the 10 November tests).

**On a computer without a usable graphics card,** Ming itself is the bottleneck by far; Moonshine Tiny adds 2–3 minutes per 3-hour book and under 200 MB of memory.

## How it's wired

- **A voice asks for it** with `listen_back = True` (a property, so it can turn off mid-book: after the graphics card fails and Kokoro takes over, chunks are voiced once, unchecked, and Kokoro reads all of the chunk the check was in the middle of). It also gives `seed` (read on every request, so a retry can change it), `fallback_voice` (its closest Kokoro voice), `sample_rate`, `voice_speed`, `threads`, `label`, and its engine build (`executable`, `builds`). Kokoro has no `listen_back`, so nothing below runs for it.
- **`listen_back.for_engine(root, engine, prep=..., language=...)`** returns the check (`SpokenTextCheck`) or `None`. The command line and the window call it through `voices.listen_back_check` once the voice has started; that passes the voice's names for the note ("the premium voice", "Kokoro's George (similar British voice)") and the run's engine builds, so the recogniser and Kokoro use the build the voice passed its self-check on. Before anything is voiced, `check.uncheckable(chunks)` refuses a book the recogniser can't hear: not English, or too much of it in another script. Then the check starts the recogniser, and stops it (and Kokoro, if it was needed) when the book ends, fails or is cancelled.
- **The recogniser** (`engines/recogniser.py`) is a second `audiocpp_server` from **the voice's own engine build**, on its CPU backend with every graphics device hidden, so the card stays the voice's. It loads one model file, `RECOGNISER` in `manifest.py`, pinned by URL and SHA-256 and marked `opt_in`: the voice that needs it adds `recogniser.required_assets()` to its own, so it's downloaded with the premium voice and never with Kokoro. `RecogniserServer.transcribe(wav)` posts `{"model": "asr", "audio": <path>, "language": "en"}` to `/v1/audio/transcriptions`; a crash is restarted once.
- **`convert_book(..., checked=check)`** calls the check from the conversion loop for every chunk, not from inside the engine (where convert's own retry would run the whole plan again). The pieces of a split chunk are joined with 50 ms gaps, in a scratch folder next to the chunk, and the chunk's file gets its final name only when all of it has passed, so resume keeps working.
- **The note survives a stop.** `convert_book` hands the check the work folder and the book's chunks before it starts (`SpokenTextCheck.resume`). The check writes down each piece Kokoro read, and why, in `read-by-fallback.json` there, whole or not at all, and the run that finishes the book counts them. A piece is named by its ID and a hash of its text, like its audio, so pieces of a chapter that is unticked now, or of a text that has changed, aren't counted. A piece that is voiced again is dropped from the file first. A damaged file is started again, and never stops the book.
- **Nothing the check decides counts against an engine update.** `WordsSkippedError` and `UncheckablePiece` are the voice's, not the build's (`spoken_check.not_the_builds_fault`), so they never roll back a new engine build. An engine that crashes under the check still does.
- **A recogniser that hears nothing** (3 empty transcripts in a row before it has heard a word) stops the book with an error, instead of sending every chunk through the whole retry plan and then to Kokoro.
- **The self-check.** `recogniser.hears(root, build, wav, text)` runs the recogniser from a new engine build on the voice's check sentence. It fails the build only when the recogniser doesn't run or hears next to nothing (fewer than 3 of the sentence's words): a few words missing are the premium voice's own skips, not the build's. Ming's self-check (`ming_check`) calls it through `audiocpp.check_build(..., listen=...)`, once the voice has said the sentence and its server has stopped, so a build that can't run the recogniser is rolled back before a book starts.

Not done yet:

- **Listening beside the voice.** Chunk *n* is checked before chunk *n + 1* is voiced. Listening to chunk *n* while the voice makes chunk *n + 1* would take it off the critical path; as it is, listening adds its own time to the book: about 2.7 minutes per 3-hour book at 2 threads.
- **Kokoro's swallowed *I*** ("One missing word", above) is not looked into, and nothing reports it.
- **Previews** (the voice screen, the Names step's listen button, the command line's preview) aren't checked, so a preview can play a skip the conversion would have fixed.
- **Other languages.** The recogniser is English-only; a book in another language is refused for a voice that needs the check. Ming speaks English and Chinese.
- **Cancel** doesn't wait for the chunk: `convert_book` registers `SpokenTextCheck.abort` with the run's `ConversionControl`, so Cancel stops the recogniser and the Kokoro fallback at once (as it stops the voice), and the run ends as cancelled. The chunk that was cut off is voiced and checked again on the next Start.

## How it was measured

**On audio.cpp 0.9.8 (14–15 December):**

- **The deliberate-skip set:** *The Gift of the Magi* read and chunked by Tomecast itself (`read_book`, text prep, 200-character chunks): 156 chunks, of which the 125 with 7 words or more each got one cut, by a fixed random seed. Ming (Q8_0, upstream's 0.9.8 Vulkan build on the NVIDIA card, template `ip`, seed 42) voiced each chunk in one of two voices, alternating, and Kokoro (Q8_0, CPU) in one of two. 500 chunks were voiced in all: the full and the short version of each of the 125, by Ming and by Kokoro.
- **Recognisers:** upstream's 0.9.8 `-portable` Vulkan build, on its CPU backend with every graphics device hidden. Each recogniser heard every chunk of both sets at 4 threads (Moonshine Small and Parakeet only the new set, Parakeet every third chunk) and every fifth chunk again at 2 threads. CPU time is the server process's own, from `/proc`; speed is audio time ÷ wall time; memory is the process's peak resident size.
- **Load:** other jobs kept the load average at 7–12 (16 threads), under the shared benchmark lock, so nothing else heavy ran at the same time.
- **Labels for the new set:** a short chunk with 2 or more words cut, or its end cut, is a skip; a Kokoro chunk as written is clean; a Ming chunk as written is a skip when most of Cohere Nano, Granite and Moonshine Small flag it. Every chunk any recogniser disagreed on was read by hand from all seven transcripts: one label was changed (a Ming chunk 5 of 7 heard whole, *"…only $1.87 with which to buy Jim a present"*). The 12 skips that remain were heard the same way by every recogniser (*"sobs, sniffles, and smiles"* without *"and smiles"*; *"said Della"* missing after a quote, twice).
- **The integration test** (`tests/test_recogniser_integration.py`, opt-in) ran Moonshine Tiny through `RecogniserServer` on Tomecast's own 0.9.4 engine build and passed.

**On audio.cpp 0.9.4 (10 November):**

- **Audio:** 376 chunks already on disk from the Ming tests of 8 and 10 November (`ming-test/runs/`): the drop scan (24 chunks × 4 Ming voices × seeds 42 and 7, plus the same 24 chunks from Kokoro af_heart as a control), 60 fresh chunks at the default settings, and the 100 chunks of the mitigation test. 43 minutes of audio, from *Alice's Adventures in Wonderland* (public domain), each chunk at most 200 characters after Tomecast's text prep.
- **Engines:** audio.cpp v0.9.4's official CPU build (the families above), whisper.cpp v1.9.5 built here for the CPU, sherpa-onnx 2.0.1 from PyPI. All with **4 threads, CPU only**: no graphics card was used.
- **Load:** other jobs kept this laptop (16 threads, 31 GB) at a load average of 20–50, with memory full and swapping. So "wall" speeds are pessimistic, and "4 cores" (audio time ÷ the engine's own CPU time ÷ 4) is what the engine does with four free cores.
- **Labels:** nobody has listened to these 376 chunks. A chunk counts as a real skip when at least two of three recognisers that heard all of them (Parakeet, Canary, Moonshine Small) flag it under the rule above, and every disagreement was read by hand (the transcripts are quoted under "Measured accuracy"). Each engine is then scored against those labels, so the numbers say how well an engine agrees with the consensus, not with a human ear. Moonshine Small, one of the three, is the bigger sibling of Moonshine Tiny, the recogniser chosen, so Tiny's agreement is partly agreement with its own family.
- **Not committed:** the scripts and transcripts live outside the repo with the other Ming test files; no audio or model files are in the repo. So the tables here can't be reproduced from the repo alone. Re-scoring the saved transcripts with this `spoken_check` (15 December) gave the same November numbers: Moonshine Tiny 86/86 with 2/290 false alarms, Citrinet 85/86 with 2/290, Cohere Nano 85/86 with 1/290.
