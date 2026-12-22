# Changelog

## [0.2.1](https://github.com/Kingskid2026/tomecast/compare/v0.2.0...v0.2.1) (2026-12-22)


### Features

* add Ming-3.0-tts as a premium voice ([#62](https://github.com/Kingskid2026/tomecast/issues/62)) ([beaf7e3](https://github.com/Kingskid2026/tomecast/commit/beaf7e3a9a3e5944d4251b4236ab4ff33911a349)), closes [#11](https://github.com/Kingskid2026/tomecast/issues/11)
* listen back for skipped words with a speech recogniser ([#65](https://github.com/Kingskid2026/tomecast/issues/65)) ([cee0a59](https://github.com/Kingskid2026/tomecast/commit/cee0a59ec5547dc70a34e59e8ae1f04ec273c9dc))
* move the voice engine to audio.cpp 0.9.8 ([#84](https://github.com/Kingskid2026/tomecast/issues/84)) ([058189e](https://github.com/Kingskid2026/tomecast/commit/058189eacd424e148b2e12ee09a5baf225cd2ef5))
* optional Docling Heron layout pass for PDF pages ([#12](https://github.com/Kingskid2026/tomecast/issues/12)) ([#59](https://github.com/Kingskid2026/tomecast/issues/59)) ([249477f](https://github.com/Kingskid2026/tomecast/commit/249477f53ae6c3177e801a7ee34b3847acb0bb84))
* read PDFs with the AI layout pass from the command line and the window ([#131](https://github.com/Kingskid2026/tomecast/issues/131)) ([489c685](https://github.com/Kingskid2026/tomecast/commit/489c685fc750feb8f4c2107024808182741e8478))
* read scanned PDFs with MiniCPM-OCR ([#14](https://github.com/Kingskid2026/tomecast/issues/14)) ([#57](https://github.com/Kingskid2026/tomecast/issues/57)) ([338e846](https://github.com/Kingskid2026/tomecast/commit/338e846c7f9ac38f347e5a68cfd299b9c6626990))
* run the AI cleanup pass on the graphics card when there's one to use ([#179](https://github.com/Kingskid2026/tomecast/issues/179)) ([7f25ff0](https://github.com/Kingskid2026/tomecast/commit/7f25ff0c6b289b5a3a6d0742cf60a5a10890a36f))
* tidy up books with a local AI pass (LFM3-1.7B), off by default ([#63](https://github.com/Kingskid2026/tomecast/issues/63)) ([3a9c7fb](https://github.com/Kingskid2026/tomecast/commit/3a9c7fb769d387cba17ce979dffc3c99b25e40bd))


### Bug Fixes

* check that contents, copyright and preview sections look the part, and clean long paragraphs fast ([#98](https://github.com/Kingskid2026/tomecast/issues/98)) ([ed1fd5f](https://github.com/Kingskid2026/tomecast/commit/ed1fd5f57052c2461e70369c7c737838c9509e44))
* check the book's text against the voice, add --language, and plain CLI messages ([#119](https://github.com/Kingskid2026/tomecast/issues/119)) ([995c8a1](https://github.com/Kingskid2026/tomecast/commit/995c8a1302926411e702eabcb575c57ab5274e7c))
* check the convert output can be written, and isn't the book ([#113](https://github.com/Kingskid2026/tomecast/issues/113)) ([b3f5bf6](https://github.com/Kingskid2026/tomecast/commit/b3f5bf67a367e4faa1d49549e7199851206a8cb6))
* compare number values in the listen-back check ([#174](https://github.com/Kingskid2026/tomecast/issues/174)) ([8f13fdb](https://github.com/Kingskid2026/tomecast/commit/8f13fdbc72e17e38d2a400fc7cd5f9a4df10424b))
* count the listen-back check in the premium voice's estimate, and show speed tests in doctor ([#156](https://github.com/Kingskid2026/tomecast/issues/156)) ([5195169](https://github.com/Kingskid2026/tomecast/commit/519516939600e06fb10ad82871b2795c88d56abe))
* don't count a DOCX's end tags toward the tag limit, so long Word books read ([#152](https://github.com/Kingskid2026/tomecast/issues/152)) ([2fb169e](https://github.com/Kingskid2026/tomecast/commit/2fb169efa33e112f79c2737779c24b1d4806a2bc))
* don't speak a note label an EPUB table of contents copied into a chapter title ([#167](https://github.com/Kingskid2026/tomecast/issues/167)) ([e960728](https://github.com/Kingskid2026/tomecast/commit/e960728c6d81df60bfe596e4fad8d160aa77f9ed))
* drop the full stop of an old ordinal or pence before a small letter ([#148](https://github.com/Kingskid2026/tomecast/issues/148)) ([919fdc9](https://github.com/Kingskid2026/tomecast/commit/919fdc9bfd1168e4a45308c3d4d315205628f7cb))
* filter book text out of terminal escapes, keep logs in order, stop tidily on hang-up ([#117](https://github.com/Kingskid2026/tomecast/issues/117)) ([3fca06c](https://github.com/Kingskid2026/tomecast/commit/3fca06cbe28f52514c633f730930f98634c1ebcb))
* find PDF run-in note labels, and keep captions to their own lines ([#125](https://github.com/Kingskid2026/tomecast/issues/125)) ([671e909](https://github.com/Kingskid2026/tomecast/commit/671e9092738ba7702f02956e7aa2a4a83182a934))
* hide the graphics card from llama-server on the CPU ([#173](https://github.com/Kingskid2026/tomecast/issues/173)) ([76f9195](https://github.com/Kingskid2026/tomecast/commit/76f9195c7896ac4a35d69b88f51db7c41245d58f))
* HTML and DOCX readers: heading levels, metadata, DOCX body walk, runs, notes and errors ([#94](https://github.com/Kingskid2026/tomecast/issues/94)) ([137a5ef](https://github.com/Kingskid2026/tomecast/commit/137a5ef165a28db70944571c02847b3972da19e7))
* install Tomecast 0.2 or newer on uv's own Python, and stop on old glibc ([#122](https://github.com/Kingskid2026/tomecast/issues/122)) ([0c9c9b8](https://github.com/Kingskid2026/tomecast/commit/0c9c9b8cdfd7d8ce4ad60e4c18a39bafa3c0be4f))
* join a large two-line PDF drop cap to its word ([#183](https://github.com/Kingskid2026/tomecast/issues/183)) ([d2c0f18](https://github.com/Kingskid2026/tomecast/commit/d2c0f18734f6708e67f61a3e2137d69397bf0d09))
* join a narrow PDF drop cap whose lines start more than 1 em from it ([#168](https://github.com/Kingskid2026/tomecast/issues/168)) ([a02bdd1](https://github.com/Kingskid2026/tomecast/commit/a02bdd1f9df7c9158a77494ce8eab74c256420e1))
* keep a mixed-case word like "Mix" in a chapter title in the list ([#151](https://github.com/Kingskid2026/tomecast/issues/151)) ([51f51f1](https://github.com/Kingskid2026/tomecast/commit/51f51f16632a683f65ac5bf1b154a04ff8ed896e))
* keep a sentence apart when it starts with a number, and say a short month on its own in full ([#140](https://github.com/Kingskid2026/tomecast/issues/140)) ([0b3b969](https://github.com/Kingskid2026/tomecast/commit/0b3b969b1dbb87956b31094743689ea177209032)), closes [#85](https://github.com/Kingskid2026/tomecast/issues/85)
* keep a unit's raised power in text PDFs instead of removing it as a footnote marker ([#166](https://github.com/Kingskid2026/tomecast/issues/166)) ([35bb192](https://github.com/Kingskid2026/tomecast/commit/35bb192a988e2d253ce6bbe41716021cad332573))
* keep epigraphs, mottoes, part headings and swallowed prose out of front matter ([#155](https://github.com/Kingskid2026/tomecast/issues/155)) ([d7fbb58](https://github.com/Kingskid2026/tomecast/commit/d7fbb58af69034c581e421465159d13cd660e314)), closes [#111](https://github.com/Kingskid2026/tomecast/issues/111)
* keep EPUB and HTML structure around drop caps, pictures and sparse TOCs ([#102](https://github.com/Kingskid2026/tomecast/issues/102)) ([100b28c](https://github.com/Kingskid2026/tomecast/commit/100b28c3a12f2fe342a18c15c7d778622a273a00))
* keep every digit of a number that opens a footnote ([#133](https://github.com/Kingskid2026/tomecast/issues/133)) ([4f0f4b4](https://github.com/Kingskid2026/tomecast/commit/4f0f4b41589a759eac0a704692d04188433a4aeb))
* keep numbered headings and note digits in cleanup ([#175](https://github.com/Kingskid2026/tomecast/issues/175)) ([97e3fc8](https://github.com/Kingskid2026/tomecast/commit/97e3fc896a4f557fae8e594322e0360764adac66))
* keep small numbered text, exponents and fractions out of PDF footnotes ([#99](https://github.com/Kingskid2026/tomecast/issues/99)) ([ec26e9c](https://github.com/Kingskid2026/tomecast/commit/ec26e9cca93680a5f3250283b85396844b8c016e))
* keep spaced ellipses, nested quotes and abbreviations inside their sentences ([#93](https://github.com/Kingskid2026/tomecast/issues/93)) ([803155a](https://github.com/Kingskid2026/tomecast/commit/803155a81ca82ec480ba86658a4686bff65720b1))
* keep text between marker characters, read page-break wrappers, tag captions and skip ruby text ([#126](https://github.com/Kingskid2026/tomecast/issues/126)) ([22b329f](https://github.com/Kingskid2026/tomecast/commit/22b329fb5ada48a7814ace29ab746cf7fad9482d))
* keep text that crashes eSpeak NG out of what the voice reads ([#177](https://github.com/Kingskid2026/tomecast/issues/177)) ([0389b53](https://github.com/Kingskid2026/tomecast/commit/0389b53e1d958797423e1a173d786ccefe8ed33e))
* keep the layout extra on re-install, and print a safe command for it ([#139](https://github.com/Kingskid2026/tomecast/issues/139)) ([62f116b](https://github.com/Kingskid2026/tomecast/commit/62f116bb30c9908145436387fd1004ad88c6c73d))
* keep the pronoun I and letters as written, and say section numbers as numbers ([#104](https://github.com/Kingskid2026/tomecast/issues/104)) ([ebf1e17](https://github.com/Kingskid2026/tomecast/commit/ebf1e178565e3b9f787c1973a9a22e14a20294bc))
* keep the space after a PDF initial that is a word of its own ([#150](https://github.com/Kingskid2026/tomecast/issues/150)) ([be3071d](https://github.com/Kingskid2026/tomecast/commit/be3071d08afbc065226ca3b87b8d6c705b95bf38))
* keep the user's ticks on a re-clean, initials in titles, and close the book on Back ([#114](https://github.com/Kingskid2026/tomecast/issues/114)) ([7f0ea6d](https://github.com/Kingskid2026/tomecast/commit/7f0ea6d2b64cd88dfb11e97be172e9a1e518eff0))
* keep words after links, afterwords and ordinal parts, skip more contents lists, and list only spoken names ([#112](https://github.com/Kingskid2026/tomecast/issues/112)) ([4e1c65d](https://github.com/Kingskid2026/tomecast/commit/4e1c65dcdabc4db7bf1c9df99cbd16698c0930de))
* leave out a caption, table or footnote the layout model finds only where the rules agree ([#182](https://github.com/Kingskid2026/tomecast/issues/182)) ([37fb4fd](https://github.com/Kingskid2026/tomecast/commit/37fb4fdf8534ca026b1841e45511c204186f628d))
* let the window stop reading a PDF ([#138](https://github.com/Kingskid2026/tomecast/issues/138)) ([49311cd](https://github.com/Kingskid2026/tomecast/commit/49311cdfd4509f1f849f9be44c3f4e465a97e962))
* limit an FB2's markup and read its HTML entities instead of refusing it ([#144](https://github.com/Kingskid2026/tomecast/issues/144)) ([5ee9f16](https://github.com/Kingskid2026/tomecast/commit/5ee9f166a8ba297047232688fde85f88e1cbab56))
* limit markup memory, read past damaged parts, refuse DOCX entities and name unreadable books ([#116](https://github.com/Kingskid2026/tomecast/issues/116)) ([cda2792](https://github.com/Kingskid2026/tomecast/commit/cda2792dc3ec39da1c16a6b477eabd7cfc6bc7aa))
* look for front matter only at the start of the book ([#107](https://github.com/Kingskid2026/tomecast/issues/107)) ([de27546](https://github.com/Kingskid2026/tomecast/commit/de275465ca1b8388eea262807f63e40cf59262f2))
* make a new engine build see every graphics card the build in use sees ([#88](https://github.com/Kingskid2026/tomecast/issues/88)) ([f7fa9a3](https://github.com/Kingskid2026/tomecast/commit/f7fa9a36c4331c4a49812549fa298e1de2518ef3))
* make Cancel stop the voice engine's request in flight ([#176](https://github.com/Kingskid2026/tomecast/issues/176)) ([fd21775](https://github.com/Kingskid2026/tomecast/commit/fd21775f592134002f256f37f30398f28b94f43a))
* move on when a voice engine is too slow or its card hangs ([#181](https://github.com/Kingskid2026/tomecast/issues/181)) ([19fdc85](https://github.com/Kingskid2026/tomecast/commit/19fdc859397bbb003ae5399d9713464c3f7e6f8a))
* name a scanned page whose only text is a stamp ([#134](https://github.com/Kingskid2026/tomecast/issues/134)) ([ef4b596](https://github.com/Kingskid2026/tomecast/commit/ef4b59626816570635d5a96a230adb35ab03e839))
* never remember a speed test pass the graphics card spent compiling shaders ([#130](https://github.com/Kingskid2026/tomecast/issues/130)) ([a7ad0d8](https://github.com/Kingskid2026/tomecast/commit/a7ad0d8bbe0a20d9f440a7c00503bc0d84a29265))
* pass tags through a metadata file, write ISO 639-2 languages and refuse huge covers ([#121](https://github.com/Kingskid2026/tomecast/issues/121)) ([718cdf4](https://github.com/Kingskid2026/tomecast/commit/718cdf4d47ef4d8ad38244f884f112d075ea3abb))
* quit the window tidily on a hang-up (SIGHUP) ([#147](https://github.com/Kingskid2026/tomecast/issues/147)) ([bbfe7a9](https://github.com/Kingskid2026/tomecast/commit/bbfe7a98e8f3fab838c220128a6c0769865c7a98))
* read a dated poem a Contents heading swallowed, and keep finding the title page after an epigraph ([#146](https://github.com/Kingskid2026/tomecast/issues/146)) ([c99ef1c](https://github.com/Kingskid2026/tomecast/commit/c99ef1cd901dd120cf254eda05fcdcc6955d04c3))
* read a paragraph's line on a PDF table's row with its paragraph ([#154](https://github.com/Kingskid2026/tomecast/issues/154)) ([bb66459](https://github.com/Kingskid2026/tomecast/commit/bb664596e7c88226d51225d447adbace201bfe88))
* read a typed dash before a number as a dash, and keep a unit's power over a page break ([#180](https://github.com/Kingskid2026/tomecast/issues/180)) ([4cbf158](https://github.com/Kingskid2026/tomecast/commit/4cbf158c0a8aa61d751ed476c23b0530ff6952cd))
* read accented and fullwidth letters, long Chinese numbers, and drop the Japanese voices ([#120](https://github.com/Kingskid2026/tomecast/issues/120)) ([c63e203](https://github.com/Kingskid2026/tomecast/commit/c63e203ab34b401ecf78519d6feab27e04732c52))
* read bad bytes, odd encodings, NULs and DOCTYPE entities without losing text ([#100](https://github.com/Kingskid2026/tomecast/issues/100)) ([30870eb](https://github.com/Kingskid2026/tomecast/commit/30870eb5359733834cac7cd735dca3c45f786555))
* read EPUB and HTML notes, back matter and hidden text the way the book tags them ([#106](https://github.com/Kingskid2026/tomecast/issues/106)) ([a463946](https://github.com/Kingskid2026/tomecast/commit/a463946b66a6627574ca0e78b4cb28b1da41c388))
* read FB2 notes as footnotes, books with huge pictures, and sniff the FB2 root ([#92](https://github.com/Kingskid2026/tomecast/issues/92)) ([9591da9](https://github.com/Kingskid2026/tomecast/commit/9591da9d9dd3e566f566de9a1d5faca397a2beaa))
* read Gutenberg TXT illustrations, italics and titled sections ([#129](https://github.com/Kingskid2026/tomecast/issues/129)) ([c8d3565](https://github.com/Kingskid2026/tomecast/commit/c8d35653c5189af9147e4169884ae03ad91f0f39))
* read PDF characters beyond U+FFFF, expert-font figures, spacing accents and monospaced text ([#97](https://github.com/Kingskid2026/tomecast/issues/97)) ([6bbfbfd](https://github.com/Kingskid2026/tomecast/commit/6bbfbfd461898f6da6931c5d11d14d6dfe2149f4))
* read PDF columns, margins, drop caps and flush paragraphs correctly ([#103](https://github.com/Kingskid2026/tomecast/issues/103)) ([e1c5508](https://github.com/Kingskid2026/tomecast/commit/e1c5508987eaa9e32562c621bc1a42540577c16e))
* read PDF running heads in pieces, section numerals, turned and damaged pages ([#101](https://github.com/Kingskid2026/tomecast/issues/101)) ([34ad6fb](https://github.com/Kingskid2026/tomecast/commit/34ad6fbf5fc5fdc1dde32d5cb5230c82c7d13ebf))
* read plain note links as note references, and keep a raised number apart from the number before it ([#153](https://github.com/Kingskid2026/tomecast/issues/153)) ([5a6dfac](https://github.com/Kingskid2026/tomecast/commit/5a6dfac8a21bcc0bb46a8cea734ef5fabb979108))
* read twin OCR boxes once and drop MiniCPM-OCR's no-text mark ([#169](https://github.com/Kingskid2026/tomecast/issues/169)) ([7fd60b6](https://github.com/Kingskid2026/tomecast/commit/7fd60b62e56abfc3e7b9ba77d7af83aa4e579d08))
* read TXT contents lists, headings, language and line-end hyphens ([#96](https://github.com/Kingskid2026/tomecast/issues/96)) ([3734e91](https://github.com/Kingskid2026/tomecast/commit/3734e91c10a88e6710cc318339dd428d721bd62b))
* read wide PDF margin notes whole after their paragraph, and read years beside prose ([#165](https://github.com/Kingskid2026/tomecast/issues/165)) ([fbbf321](https://github.com/Kingskid2026/tomecast/commit/fbbf321c8b6de8e7e33539103d2e3cb43cb2b633))
* refuse stamped PDF scans, name picture pages, and limit covers and page counts ([#115](https://github.com/Kingskid2026/tomecast/issues/115)) ([1e212d2](https://github.com/Kingskid2026/tomecast/commit/1e212d24938fae5332f5f54905beaed7a8a908a7))
* repaint only the sentence grid's changed rows, and hide a cover that won't show ([#127](https://github.com/Kingskid2026/tomecast/issues/127)) ([b65e019](https://github.com/Kingskid2026/tomecast/commit/b65e019eb0a15bc547f89442d78f605c974cf6ee))
* restart the voice engine when one request runs out of time ([#164](https://github.com/Kingskid2026/tomecast/issues/164)) ([5aceac0](https://github.com/Kingskid2026/tomecast/commit/5aceac052319f863240cc4e7b79a375b71c316ff))
* roll back an engine build that loses the graphics card on every book ([#136](https://github.com/Kingskid2026/tomecast/issues/136)) ([fd08663](https://github.com/Kingskid2026/tomecast/commit/fd08663ad0095479c0e2f269e2b044097897aad7)), closes [#86](https://github.com/Kingskid2026/tomecast/issues/86)
* run the voice check in the window too ([#137](https://github.com/Kingskid2026/tomecast/issues/137)) ([17f130f](https://github.com/Kingskid2026/tomecast/commit/17f130f0ffc376eb38fe4b2ae5a78823a5c8618f))
* say "the 21st of May" without a second "the" ([5341425](https://github.com/Kingskid2026/tomecast/commit/53414259c8014355fbadf2c9e88f432dd745df2c))
* say a full disk, failed downloads and unreadable lists plainly in the window ([#124](https://github.com/Kingskid2026/tomecast/issues/124)) ([276f1c6](https://github.com/Kingskid2026/tomecast/commit/276f1c677c9557609f583797fd37221c73e4b3f5))
* say a lone Roman numeral as a number ([#162](https://github.com/Kingskid2026/tomecast/issues/162)) ([50eb7aa](https://github.com/Kingskid2026/tomecast/commit/50eb7aa3a90b9a91157e9427bd4b824c3d4d35f3))
* say a.m., dotted times, St./Dr., &c., units and symbols as meant ([#109](https://github.com/Kingskid2026/tomecast/issues/109)) ([7db4fcd](https://github.com/Kingskid2026/tomecast/commit/7db4fcdbf82757213db164467a841a32836caf37))
* say bigger fractions, hyphenated mixed fractions, ranges and number signs ([#105](https://github.com/Kingskid2026/tomecast/issues/105)) ([b3ba460](https://github.com/Kingskid2026/tomecast/commit/b3ba460db158062f8396fb1e3ec23cbcf6b0fc76))
* say French titles, comparisons, roots, hyperbolic functions and squared units in words ([#178](https://github.com/Kingskid2026/tomecast/issues/178)) ([39351a1](https://github.com/Kingskid2026/tomecast/commit/39351a1ead81a1916b65c22d7ad73cf470339579))
* say full disks and unwritable folders plainly, and note low disk space before voicing ([#145](https://github.com/Kingskid2026/tomecast/issues/145)) ([a3a4553](https://github.com/Kingskid2026/tomecast/commit/a3a4553f832e449457caef4c8c77aacce0a5f837))
* say money scales, ranges, shillings and pence, old ordinals and leading decimals ([#108](https://github.com/Kingskid2026/tomecast/issues/108)) ([6053e0f](https://github.com/Kingskid2026/tomecast/commit/6053e0f1f10017b7a8d78a8bbfaeb2a32aa651c0))
* say powers, primes, stone weights and section numerals, and count consumed words ([#141](https://github.com/Kingskid2026/tomecast/issues/141)) ([c33a3a4](https://github.com/Kingskid2026/tomecast/commit/c33a3a4ac45d37769bc35ad6a801aee170cc178f))
* say Stop preview, play edited TRY ANY WORD text, follow KDE's animation setting ([#123](https://github.com/Kingskid2026/tomecast/issues/123)) ([a4deaa7](https://github.com/Kingskid2026/tomecast/commit/a4deaa71e6ee97e0df9bd964ff48b72172b5a12d))
* say what happened when the card fails at the start, and re-test twin cards by bus ID ([#171](https://github.com/Kingskid2026/tomecast/issues/171)) ([5c7856e](https://github.com/Kingskid2026/tomecast/commit/5c7856e44c689727dd608eeb6cd8a7197461c0e5))
* say when saved progress can't be reused, and name damaged models ([#170](https://github.com/Kingskid2026/tomecast/issues/170)) ([1f35eb2](https://github.com/Kingskid2026/tomecast/commit/1f35eb292322ed6028d8ca261025b6cf2bc99d91))
* say years in more year places, keep a short month's full stop, and read number chains ([#128](https://github.com/Kingskid2026/tomecast/issues/128)) ([5246437](https://github.com/Kingskid2026/tomecast/commit/5246437139445a8128a517e81130e4380645241e))
* scan a DOCTYPE subset in linear time, and refuse a comment that never ends ([#172](https://github.com/Kingskid2026/tomecast/issues/172)) ([0bc2fe6](https://github.com/Kingskid2026/tomecast/commit/0bc2fe699d2ed449a2154bbd7f38d7cb714ed570))
* show an engine failure as one sentence, with its log on stderr ([#149](https://github.com/Kingskid2026/tomecast/issues/149)) ([75bc969](https://github.com/Kingskid2026/tomecast/commit/75bc9697ed3b1af46ee9f6828289ed96be7e1b09))
* show the real voice count, and keep "Chapter Seven Seas" whole in the chapter list ([#135](https://github.com/Kingskid2026/tomecast/issues/135)) ([5a7e73c](https://github.com/Kingskid2026/tomecast/commit/5a7e73c80cd1557b53850dcbbb9b0196fc9810d5))
* speak a scanned foot line as text unless the page marks it as a note ([#163](https://github.com/Kingskid2026/tomecast/issues/163)) ([0f69b04](https://github.com/Kingskid2026/tomecast/commit/0f69b0435f03f8b7165a6f1fb6ea492e5e63fed7))
* speed test warm-up, capitals in respellings and abbreviations in the names list ([#91](https://github.com/Kingskid2026/tomecast/issues/91)) ([fa322ec](https://github.com/Kingskid2026/tomecast/commit/fa322ec3aefaf2bf61aec158cba1bb132aa8aa3f))
* start PDF chapters at their bookmarked headings, split contents from a preface, and drop Project Gutenberg boilerplate ([#95](https://github.com/Kingskid2026/tomecast/issues/95)) ([6ffe747](https://github.com/Kingskid2026/tomecast/commit/6ffe747400c346e0012ea6d8ba6a6cfdd99c1d45))
* stop downloads at the pinned size, check free space first, and end the progress line ([#118](https://github.com/Kingskid2026/tomecast/issues/118)) ([b85be5c](https://github.com/Kingskid2026/tomecast/commit/b85be5cedbbcc73fc0cec04b1bcd465e41619f11))
* strip eSpeak's language-switch tags in the voice engine ([#132](https://github.com/Kingskid2026/tomecast/issues/132)) ([c84abec](https://github.com/Kingskid2026/tomecast/commit/c84abec7b4d92c3dc3f36e6ddc289729f080b0ac))
* turn MiniCPM-OCR's LaTeX into plain text before it is spoken ([#160](https://github.com/Kingskid2026/tomecast/issues/160)) ([2bbc20f](https://github.com/Kingskid2026/tomecast/commit/2bbc20fe1798ddd7dfb3427a7d3b03cea2cdb319))
* wait longer for the card list, and try the card when it doesn't answer ([#159](https://github.com/Kingskid2026/tomecast/issues/159)) ([b970244](https://github.com/Kingskid2026/tomecast/commit/b970244645d34e80e74261d04bebd4d3f64222c6))


### Documentation

* mark 0.2.0 as released in the README roadmap ([#78](https://github.com/Kingskid2026/tomecast/issues/78)) ([daed18e](https://github.com/Kingskid2026/tomecast/commit/daed18eadcd774a33d1b3541c27f298e15c9834c))

## [0.2.0](https://github.com/Kingskid2026/tomecast/compare/v0.1.2...v0.2.0) (2026-11-11)


### Features

* a Names step in the window to hear and fix how names are said ([#45](https://github.com/Kingskid2026/tomecast/issues/45)) ([f54c47e](https://github.com/Kingskid2026/tomecast/commit/f54c47ead4d04c14dab1791e574c3805a2ca98ea))
* carry on on the CPU with the same voice when the graphics card runs out of memory ([#55](https://github.com/Kingskid2026/tomecast/issues/55)) ([9a4dedd](https://github.com/Kingskid2026/tomecast/commit/9a4deddc2342c306ac54be3e76539398443e7b2c))
* install the sentence-grid app icon, with PNG sizes ([#44](https://github.com/Kingskid2026/tomecast/issues/44)) ([5be1914](https://github.com/Kingskid2026/tomecast/commit/5be19143c6a4a3fd1060118b3624d899cf0aeafc))
* run the voice engine on distros older than glibc 2.43 ([#27](https://github.com/Kingskid2026/tomecast/issues/27)) ([97344d0](https://github.com/Kingskid2026/tomecast/commit/97344d01d69809f3143cd0c6d0e9c9f089326afa))
* switch engine builds only after a self-check, and measure the speed ([#47](https://github.com/Kingskid2026/tomecast/issues/47)) ([25bbf97](https://github.com/Kingskid2026/tomecast/commit/25bbf97372973be2225f83f627b45dec85cd24a2))


### Bug Fixes

* check the convert output before voicing, find uv where it went, and run real conversions for every CLI change ([#72](https://github.com/Kingskid2026/tomecast/issues/72)) ([2828581](https://github.com/Kingskid2026/tomecast/commit/2828581388cc9724818c08e5a2b1eb3c06bcda1f))
* free the graphics card when it's switched off, and keep the first click on a fix ([#71](https://github.com/Kingskid2026/tomecast/issues/71)) ([b3d55b8](https://github.com/Kingskid2026/tomecast/commit/b3d55b8ed4421e7e7c7194fab16578db3ff8d5b9))
* keep the app icon crisp at 16 and 24 px ([#48](https://github.com/Kingskid2026/tomecast/issues/48)) ([24c0789](https://github.com/Kingskid2026/tomecast/commit/24c078903dc5ddc46a619bc6c92142c6c7fb87d3))
* keep the time-stretch for books made in the window above 1.5x ([#74](https://github.com/Kingskid2026/tomecast/issues/74)) ([a0298f6](https://github.com/Kingskid2026/tomecast/commit/a0298f60668a1ce2b70a33ccdee2e76c30d9518e))
* keep words with ligatures whole when reading PDFs ([#75](https://github.com/Kingskid2026/tomecast/issues/75)) ([af7ab98](https://github.com/Kingskid2026/tomecast/commit/af7ab98288765a74ce56f1dfcc89770aa50c4d02))
* let the book's pronunciation list win in every case ([#46](https://github.com/Kingskid2026/tomecast/issues/46)) ([3bac0e1](https://github.com/Kingskid2026/tomecast/commit/3bac0e1f5209660c5ca7b7d8bf7e76f4c54ca442))
* measure speed and time left on voicing alone, stretch CLI previews, keep the card's name ([#69](https://github.com/Kingskid2026/tomecast/issues/69)) ([9d49a85](https://github.com/Kingskid2026/tomecast/commit/9d49a85430aba4f211bfe575c3e11bda2ae7c4fd))
* re-voice damaged chunks, free the install lock while asking, fix version rollbacks ([#73](https://github.com/Kingskid2026/tomecast/issues/73)) ([3ae104b](https://github.com/Kingskid2026/tomecast/commit/3ae104bc8a0582f32fcf440e9246b30ddaac93a6))
* read private-use fi and fl ligatures, and pin the same-glyph rule ([#76](https://github.com/Kingskid2026/tomecast/issues/76)) ([bbe1f07](https://github.com/Kingskid2026/tomecast/commit/bbe1f076f9ae44809e74446187f1b00d5d9e49dc))
* refuse IPA in pronunciation lists, not only /slashes/ ([#64](https://github.com/Kingskid2026/tomecast/issues/64)) ([f81c56d](https://github.com/Kingskid2026/tomecast/commit/f81c56dde77b00d95973173d5c87e23e82695a1a))
* roll back failed engine updates, and other review fixes for [#47](https://github.com/Kingskid2026/tomecast/issues/47) ([#50](https://github.com/Kingskid2026/tomecast/issues/50)) ([d799221](https://github.com/Kingskid2026/tomecast/commit/d799221b232d352b9a1868e39594d1b64c693ce4))
* second round of review fixes for engine switching ([#51](https://github.com/Kingskid2026/tomecast/issues/51)) ([154a5dd](https://github.com/Kingskid2026/tomecast/commit/154a5dd99b32a1a5aa2ee0b47657617698f3501b))
* stop the engine without segfaults, say when a restart left the card, quit on an early Ctrl-C ([#70](https://github.com/Kingskid2026/tomecast/issues/70)) ([9559d12](https://github.com/Kingskid2026/tomecast/commit/9559d1207cccac3a5673e88e2d5bde82c8b09fd5))
* tidy up engine switching and the graphics-card fallback ([#53](https://github.com/Kingskid2026/tomecast/issues/53)) ([#66](https://github.com/Kingskid2026/tomecast/issues/66)) ([b822231](https://github.com/Kingskid2026/tomecast/commit/b822231ba9c3b4db55845b6725d5c07597f6dd46))


### Documentation

* bring the README up to date for 0.2.0 ([#56](https://github.com/Kingskid2026/tomecast/issues/56)) ([5400542](https://github.com/Kingskid2026/tomecast/commit/5400542809ae1a9279936ca0abc5b8f60e72e526))
* drop the code of conduct, and the 'paused' note ([#42](https://github.com/Kingskid2026/tomecast/issues/42)) ([02493a1](https://github.com/Kingskid2026/tomecast/commit/02493a17d90581b48763d44147a545f88a9ed96b))
* say what happens when the graphics card runs out of memory ([#60](https://github.com/Kingskid2026/tomecast/issues/60)) ([c70294f](https://github.com/Kingskid2026/tomecast/commit/c70294f686cbd3297b42f42ddfaed9bc002ceeff))

## [0.1.2](https://github.com/Kingskid2026/tomecast/compare/v0.1.1...v0.1.2) (2026-11-05)


### Features

* MP3 output, one file per chapter ([#35](https://github.com/Kingskid2026/tomecast/issues/35)) ([7086ca2](https://github.com/Kingskid2026/tomecast/commit/7086ca2dbbef1b219a264e7653ffd8c079a14dff))
* read PDF books and clean up the page furniture ([#37](https://github.com/Kingskid2026/tomecast/issues/37)) ([2f8e3d0](https://github.com/Kingskid2026/tomecast/commit/2f8e3d02f43d702adff20c32a93ee37ecc4eaab9))
* say numbers, abbreviations and names right ([#36](https://github.com/Kingskid2026/tomecast/issues/36)) ([861927e](https://github.com/Kingskid2026/tomecast/commit/861927e7dc3864a0a70da729961ced26e4bc8a29))


### Documentation

* mark Tomecast as a preview and lay out the roadmap to 1.0 ([#41](https://github.com/Kingskid2026/tomecast/issues/41)) ([86c5bd2](https://github.com/Kingskid2026/tomecast/commit/86c5bd26ab25e881bbc5b87e2a436d47973c3deb))

## [0.1.1](https://github.com/Kingskid2026/tomecast/compare/v0.1.0...v0.1.1) (2026-11-05)


### Features

* read DOCX, FB2, TXT and HTML books ([#31](https://github.com/Kingskid2026/tomecast/issues/31)) ([058d162](https://github.com/Kingskid2026/tomecast/commit/058d162bd2b20c9139efb73a607f9dd954b6eb39))


### Bug Fixes

* start the voice engine on a fresh port if its port was taken ([#33](https://github.com/Kingskid2026/tomecast/issues/33)) ([63c7ae4](https://github.com/Kingskid2026/tomecast/commit/63c7ae4fbfffcc862dc7f40f9c12f23005760de2))
* the installer always finds the newest release ([#29](https://github.com/Kingskid2026/tomecast/issues/29)) ([3439509](https://github.com/Kingskid2026/tomecast/commit/34395098ad33102ab9e9f3ba53243d034b623ac8))
* the window quits cleanly on SIGTERM and Ctrl-C ([#30](https://github.com/Kingskid2026/tomecast/issues/30)) ([a9300c3](https://github.com/Kingskid2026/tomecast/commit/a9300c350644b9de7c5513474cfc9bb66b6cddff))

## [0.1.0](https://github.com/Kingskid2026/tomecast/compare/v0.0.2...v0.1.0) (2026-11-05)


### Features

* desktop window ([#26](https://github.com/Kingskid2026/tomecast/issues/26)) ([591c743](https://github.com/Kingskid2026/tomecast/commit/591c74396f66e895d5303d26f01c2e33a8debb12))
* use the graphics card through the installed driver ([#28](https://github.com/Kingskid2026/tomecast/issues/28)) ([ed06533](https://github.com/Kingskid2026/tomecast/commit/ed06533bbab73e7c0efa0d9fcba930d6ffa32434))


### Documentation

* design updates from the mockup review (art, dots, resizing) ([#24](https://github.com/Kingskid2026/tomecast/issues/24)) ([63727d5](https://github.com/Kingskid2026/tomecast/commit/63727d53d70c697d0a49c3a7200498a721933970))
* point the one-line install at a URL that works ([#25](https://github.com/Kingskid2026/tomecast/issues/25)) ([f7a9a25](https://github.com/Kingskid2026/tomecast/commit/f7a9a258304a15549ff795811f2a9eea7ca8a1b4))
* record the Night Studio GUI design and who owns it ([#20](https://github.com/Kingskid2026/tomecast/issues/20)) ([83a4d1f](https://github.com/Kingskid2026/tomecast/commit/83a4d1f66805cdf9d154d294a6ffc4b9c66e1da4))

## [0.0.2](https://github.com/Kingskid2026/tomecast/compare/v0.0.1...v0.0.2) (2026-11-05)


### Features

* convert EPUB books to M4B audiobooks with Kokoro ([#19](https://github.com/Kingskid2026/tomecast/issues/19)) ([3830d54](https://github.com/Kingskid2026/tomecast/commit/3830d54c137b8e0e0220b974d3c75c9c7848b69d))

## 0.0.1 (2026-11-05)


### Features

* initial project setup with a `tomecast --version` command ([ebe60d5](https://github.com/Kingskid2026/tomecast/commit/ebe60d52e70efb26a50ce2f727478aa6ce7a0f4c))


### Continuous Integration

* pin the first release to 0.0.1 ([#17](https://github.com/Kingskid2026/tomecast/issues/17)) ([b23e5e7](https://github.com/Kingskid2026/tomecast/commit/b23e5e755c90564bd3213262f16ddb5cebce484f))
