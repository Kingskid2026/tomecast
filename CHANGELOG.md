# Changelog

## [0.2.1](https://github.com/Kingskid2026/tomecast/compare/v0.2.0...v0.2.1) (2026-12-15)


### Features

* add Ming-3.0-tts as a premium voice ([#62](https://github.com/Kingskid2026/tomecast/issues/62)) ([beaf7e3](https://github.com/Kingskid2026/tomecast/commit/beaf7e3a9a3e5944d4251b4236ab4ff33911a349)), closes [#11](https://github.com/Kingskid2026/tomecast/issues/11)
* listen back for skipped words with a speech recogniser ([#65](https://github.com/Kingskid2026/tomecast/issues/65)) ([cee0a59](https://github.com/Kingskid2026/tomecast/commit/cee0a59ec5547dc70a34e59e8ae1f04ec273c9dc))
* move the voice engine to audio.cpp 0.9.8 ([#84](https://github.com/Kingskid2026/tomecast/issues/84)) ([058189e](https://github.com/Kingskid2026/tomecast/commit/058189eacd424e148b2e12ee09a5baf225cd2ef5))
* optional Docling Heron layout pass for PDF pages ([#12](https://github.com/Kingskid2026/tomecast/issues/12)) ([#59](https://github.com/Kingskid2026/tomecast/issues/59)) ([249477f](https://github.com/Kingskid2026/tomecast/commit/249477f53ae6c3177e801a7ee34b3847acb0bb84))
* read PDFs with the AI layout pass from the command line and the window ([#131](https://github.com/Kingskid2026/tomecast/issues/131)) ([489c685](https://github.com/Kingskid2026/tomecast/commit/489c685fc750feb8f4c2107024808182741e8478))


### Bug Fixes

* check that contents, copyright and preview sections look the part, and clean long paragraphs fast ([#98](https://github.com/Kingskid2026/tomecast/issues/98)) ([ed1fd5f](https://github.com/Kingskid2026/tomecast/commit/ed1fd5f57052c2461e70369c7c737838c9509e44))
* check the book's text against the voice, add --language, and plain CLI messages ([#119](https://github.com/Kingskid2026/tomecast/issues/119)) ([995c8a1](https://github.com/Kingskid2026/tomecast/commit/995c8a1302926411e702eabcb575c57ab5274e7c))
* check the convert output can be written, and isn't the book ([#113](https://github.com/Kingskid2026/tomecast/issues/113)) ([b3f5bf6](https://github.com/Kingskid2026/tomecast/commit/b3f5bf67a367e4faa1d49549e7199851206a8cb6))
* filter book text out of terminal escapes, keep logs in order, stop tidily on hang-up ([#117](https://github.com/Kingskid2026/tomecast/issues/117)) ([3fca06c](https://github.com/Kingskid2026/tomecast/commit/3fca06cbe28f52514c633f730930f98634c1ebcb))
* HTML and DOCX readers: heading levels, metadata, DOCX body walk, runs, notes and errors ([#94](https://github.com/Kingskid2026/tomecast/issues/94)) ([137a5ef](https://github.com/Kingskid2026/tomecast/commit/137a5ef165a28db70944571c02847b3972da19e7))
* install Tomecast 0.2 or newer on uv's own Python, and stop on old glibc ([#122](https://github.com/Kingskid2026/tomecast/issues/122)) ([0c9c9b8](https://github.com/Kingskid2026/tomecast/commit/0c9c9b8cdfd7d8ce4ad60e4c18a39bafa3c0be4f))
* keep EPUB and HTML structure around drop caps, pictures and sparse TOCs ([#102](https://github.com/Kingskid2026/tomecast/issues/102)) ([100b28c](https://github.com/Kingskid2026/tomecast/commit/100b28c3a12f2fe342a18c15c7d778622a273a00))
* keep small numbered text, exponents and fractions out of PDF footnotes ([#99](https://github.com/Kingskid2026/tomecast/issues/99)) ([ec26e9c](https://github.com/Kingskid2026/tomecast/commit/ec26e9cca93680a5f3250283b85396844b8c016e))
* keep spaced ellipses, nested quotes and abbreviations inside their sentences ([#93](https://github.com/Kingskid2026/tomecast/issues/93)) ([803155a](https://github.com/Kingskid2026/tomecast/commit/803155a81ca82ec480ba86658a4686bff65720b1))
* keep text between marker characters, read page-break wrappers, tag captions and skip ruby text ([#126](https://github.com/Kingskid2026/tomecast/issues/126)) ([22b329f](https://github.com/Kingskid2026/tomecast/commit/22b329fb5ada48a7814ace29ab746cf7fad9482d))
* keep the pronoun I and letters as written, and say section numbers as numbers ([#104](https://github.com/Kingskid2026/tomecast/issues/104)) ([ebf1e17](https://github.com/Kingskid2026/tomecast/commit/ebf1e178565e3b9f787c1973a9a22e14a20294bc))
* keep the user's ticks on a re-clean, initials in titles, and close the book on Back ([#114](https://github.com/Kingskid2026/tomecast/issues/114)) ([7f0ea6d](https://github.com/Kingskid2026/tomecast/commit/7f0ea6d2b64cd88dfb11e97be172e9a1e518eff0))
* keep words after links, afterwords and ordinal parts, skip more contents lists, and list only spoken names ([#112](https://github.com/Kingskid2026/tomecast/issues/112)) ([4e1c65d](https://github.com/Kingskid2026/tomecast/commit/4e1c65dcdabc4db7bf1c9df99cbd16698c0930de))
* look for front matter only at the start of the book ([#107](https://github.com/Kingskid2026/tomecast/issues/107)) ([de27546](https://github.com/Kingskid2026/tomecast/commit/de275465ca1b8388eea262807f63e40cf59262f2))
* make a new engine build see every graphics card the build in use sees ([#88](https://github.com/Kingskid2026/tomecast/issues/88)) ([f7fa9a3](https://github.com/Kingskid2026/tomecast/commit/f7fa9a36c4331c4a49812549fa298e1de2518ef3))
* never remember a speed test pass the graphics card spent compiling shaders ([#130](https://github.com/Kingskid2026/tomecast/issues/130)) ([a7ad0d8](https://github.com/Kingskid2026/tomecast/commit/a7ad0d8bbe0a20d9f440a7c00503bc0d84a29265))
* pass tags through a metadata file, write ISO 639-2 languages and refuse huge covers ([#121](https://github.com/Kingskid2026/tomecast/issues/121)) ([718cdf4](https://github.com/Kingskid2026/tomecast/commit/718cdf4d47ef4d8ad38244f884f112d075ea3abb))
* read accented and fullwidth letters, long Chinese numbers, and drop the Japanese voices ([#120](https://github.com/Kingskid2026/tomecast/issues/120)) ([c63e203](https://github.com/Kingskid2026/tomecast/commit/c63e203ab34b401ecf78519d6feab27e04732c52))
* read bad bytes, odd encodings, NULs and DOCTYPE entities without losing text ([#100](https://github.com/Kingskid2026/tomecast/issues/100)) ([30870eb](https://github.com/Kingskid2026/tomecast/commit/30870eb5359733834cac7cd735dca3c45f786555))
* read EPUB and HTML notes, back matter and hidden text the way the book tags them ([#106](https://github.com/Kingskid2026/tomecast/issues/106)) ([a463946](https://github.com/Kingskid2026/tomecast/commit/a463946b66a6627574ca0e78b4cb28b1da41c388))
* read FB2 notes as footnotes, books with huge pictures, and sniff the FB2 root ([#92](https://github.com/Kingskid2026/tomecast/issues/92)) ([9591da9](https://github.com/Kingskid2026/tomecast/commit/9591da9d9dd3e566f566de9a1d5faca397a2beaa))
* read PDF characters beyond U+FFFF, expert-font figures, spacing accents and monospaced text ([#97](https://github.com/Kingskid2026/tomecast/issues/97)) ([6bbfbfd](https://github.com/Kingskid2026/tomecast/commit/6bbfbfd461898f6da6931c5d11d14d6dfe2149f4))
* read PDF running heads in pieces, section numerals, turned and damaged pages ([#101](https://github.com/Kingskid2026/tomecast/issues/101)) ([34ad6fb](https://github.com/Kingskid2026/tomecast/commit/34ad6fbf5fc5fdc1dde32d5cb5230c82c7d13ebf))
* read TXT contents lists, headings, language and line-end hyphens ([#96](https://github.com/Kingskid2026/tomecast/issues/96)) ([3734e91](https://github.com/Kingskid2026/tomecast/commit/3734e91c10a88e6710cc318339dd428d721bd62b))
* refuse stamped PDF scans, name picture pages, and limit covers and page counts ([#115](https://github.com/Kingskid2026/tomecast/issues/115)) ([1e212d2](https://github.com/Kingskid2026/tomecast/commit/1e212d24938fae5332f5f54905beaed7a8a908a7))
* repaint only the sentence grid's changed rows, and hide a cover that won't show ([#127](https://github.com/Kingskid2026/tomecast/issues/127)) ([b65e019](https://github.com/Kingskid2026/tomecast/commit/b65e019eb0a15bc547f89442d78f605c974cf6ee))
* say "the 21st of May" without a second "the" ([5341425](https://github.com/Kingskid2026/tomecast/commit/53414259c8014355fbadf2c9e88f432dd745df2c))
* say a full disk, failed downloads and unreadable lists plainly in the window ([#124](https://github.com/Kingskid2026/tomecast/issues/124)) ([276f1c6](https://github.com/Kingskid2026/tomecast/commit/276f1c677c9557609f583797fd37221c73e4b3f5))
* say a.m., dotted times, St./Dr., &c., units and symbols as meant ([#109](https://github.com/Kingskid2026/tomecast/issues/109)) ([7db4fcd](https://github.com/Kingskid2026/tomecast/commit/7db4fcdbf82757213db164467a841a32836caf37))
* say bigger fractions, hyphenated mixed fractions, ranges and number signs ([#105](https://github.com/Kingskid2026/tomecast/issues/105)) ([b3ba460](https://github.com/Kingskid2026/tomecast/commit/b3ba460db158062f8396fb1e3ec23cbcf6b0fc76))
* say money scales, ranges, shillings and pence, old ordinals and leading decimals ([#108](https://github.com/Kingskid2026/tomecast/issues/108)) ([6053e0f](https://github.com/Kingskid2026/tomecast/commit/6053e0f1f10017b7a8d78a8bbfaeb2a32aa651c0))
* say Stop preview, play edited TRY ANY WORD text, follow KDE's animation setting ([#123](https://github.com/Kingskid2026/tomecast/issues/123)) ([a4deaa7](https://github.com/Kingskid2026/tomecast/commit/a4deaa71e6ee97e0df9bd964ff48b72172b5a12d))
* say years in more year places, keep a short month's full stop, and read number chains ([#128](https://github.com/Kingskid2026/tomecast/issues/128)) ([5246437](https://github.com/Kingskid2026/tomecast/commit/5246437139445a8128a517e81130e4380645241e))
* speed test warm-up, capitals in respellings and abbreviations in the names list ([#91](https://github.com/Kingskid2026/tomecast/issues/91)) ([fa322ec](https://github.com/Kingskid2026/tomecast/commit/fa322ec3aefaf2bf61aec158cba1bb132aa8aa3f))
* start PDF chapters at their bookmarked headings, split contents from a preface, and drop Project Gutenberg boilerplate ([#95](https://github.com/Kingskid2026/tomecast/issues/95)) ([6ffe747](https://github.com/Kingskid2026/tomecast/commit/6ffe747400c346e0012ea6d8ba6a6cfdd99c1d45))
* stop downloads at the pinned size, check free space first, and end the progress line ([#118](https://github.com/Kingskid2026/tomecast/issues/118)) ([b85be5c](https://github.com/Kingskid2026/tomecast/commit/b85be5cedbbcc73fc0cec04b1bcd465e41619f11))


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
