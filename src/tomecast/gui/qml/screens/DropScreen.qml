// Drop a book: the Cantoria in dots, "DROP A BOOK HERE", and Choose a book (Main.dc.html).
// While a file is dragged over the window, "DROP A BOOK HERE" turns the accent colour.
// A scan (design 2A, mockups/0.3.0/scan-A.html): the words change in place to THIS PDF IS A
// SCAN with Read the pages and Choose another book, then to the page grid, one dot per page,
// while the pages are read (Backend.scanState "question", then "reading").
import QtQuick
import QtQuick.Dialogs
import QtQuick.Layouts
import TomecastNative
import ".."
import "../components"

ScreenPage {
    id: page

    // A file is being dragged over the window.
    property bool dragActive: false
    readonly property bool asking: Backend.scanState === "question"
    readonly property bool scanning: Backend.scanState === "reading"
    readonly property string titleText: Backend.scanState !== "" ? Backend.scanTitle
                                        : Backend.loading ? "READING THE BOOK…" : "DROP A BOOK HERE"
    readonly property color titleColor: dragActive ? Theme.accent : Theme.text
    readonly property string artDescription: "Luca della Robbia's Cantoria, marble children singing, shown as dots"

    function chooseBook() {
        // A file:// URL from the backend (a plain path also works).
        const folder = Backend.chooseBookFolder()
        if (folder !== "")
            fileDialog.currentFolder = folder.indexOf("file:") === 0 ? folder : "file://" + folder
        fileDialog.open()
    }

    objectName: "dropScreen"
    designHeight: 720
    // The mockup's page padding is 28 px top and bottom (24 px narrow).
    bottomPadding: narrow ? Theme.narrowPadBottom : Theme.pageTop
    sectionGap: narrow ? Theme.narrowGap : 24
    Accessible.role: Accessible.Pane
    Accessible.name: "Drop a book"

    Header {
        Layout.fillWidth: true

        MonoLabel {
            objectName: "hardwareLabel"
            text: Backend.hardwareLabel
        }
    }

    // The field: 40 px padding around a content box at least 520 px tall.
    Item {
        id: field
        objectName: "dropZone"
        readonly property real room: width - 2 * 40

        Layout.fillWidth: true
        Layout.fillHeight: true
        Layout.minimumHeight: Math.max(520, art.implicitHeight) + 2 * 40

        GridLayout {
            id: art
            // Art beside the words, or above them (centred) when they don't fit side by side.
            readonly property bool sideBySide: 240 + 56 + 420 <= field.room

            anchors.centerIn: parent
            width: sideBySide ? implicitWidth : Math.min(field.room, 420)
            columns: sideBySide ? 2 : 1
            columnSpacing: 56
            rowSpacing: 56

            DotImage {
                objectName: "artImage"
                Layout.alignment: art.sideBySide ? Qt.AlignVCenter : Qt.AlignHCenter
                source: Backend.artSource
                displayWidth: 240
                placeholderHeight: 358
                description: page.artDescription
            }

            ColumnLayout {
                Layout.alignment: Qt.AlignVCenter
                Layout.maximumWidth: 420
                Layout.preferredWidth: Math.min(420, field.room)
                spacing: 18

                MonoLabel {
                    objectName: "dropTitle"
                    Layout.fillWidth: true
                    text: page.titleText
                    size: 15
                    font.weight: Font.Medium
                    tracking: 0.18
                    color: page.titleColor
                    wrapMode: Text.Wrap

                    Behavior on color {
                        enabled: Theme.motion
                        ColorAnimation { duration: Theme.quickMs }
                    }
                }

                // Reading a scan: one dot per page. Pages read are in the text colour, the one
                // being read in the accent; the rest wait, and so do pages it couldn't read.
                DotMeter {
                    objectName: "scanPageGrid"
                    Layout.fillWidth: true
                    visible: page.scanning
                    count: Backend.scanPages
                    lit: Backend.scanDone
                    colorAt: function(index) {
                        if (index === Backend.scanCurrent)
                            return Theme.accent
                        if (index < Backend.scanDone && Backend.scanUnread.indexOf(index) < 0)
                            return Theme.text
                        return Theme.wait
                    }
                    Accessible.name: Backend.scanDone + " of " + Backend.scanPages + " pages read"
                }

                MonoLabel {
                    objectName: "scanStatus"
                    Layout.fillWidth: true
                    visible: page.scanning
                    text: Backend.scanStatus
                    tracking: 0.14
                    wrapMode: Text.Wrap
                }

                Text {
                    objectName: "dropText"
                    Layout.fillWidth: true
                    text: page.asking
                          ? "Its pages are pictures, with no text in them. Tomecast can read them with an OCR model, right on this computer. Then you choose chapters as usual."
                          : page.scanning
                            ? "Pages are saved as they’re read. If you stop, it carries on from here next time."
                            : "Tomecast turns it into an audiobook with chapters, right on this computer."
                    color: Theme.muted
                    font.family: Theme.sans
                    font.pixelSize: 15
                    lineHeightMode: Text.FixedHeight
                    lineHeight: 24
                    wrapMode: Text.Wrap
                    textFormat: Text.PlainText
                }

                MonoLabel {
                    objectName: "formatsLabel"
                    Layout.fillWidth: true
                    visible: Backend.scanState === ""
                    text: Backend.formatsLabel
                    tracking: 0.14
                    wrapMode: Text.Wrap
                }

                // The scan question: the book and the time here, then the model, the download
                // and the licence. Read the pages is the consent.
                ColumnLayout {
                    Layout.fillWidth: true
                    visible: page.asking
                    spacing: 6

                    MonoLabel {
                        objectName: "scanFacts"
                        Layout.fillWidth: true
                        text: Backend.scanFacts
                        tracking: 0.14
                        wrapMode: Text.Wrap
                    }

                    MonoLabel {
                        objectName: "scanModelLine"
                        Layout.fillWidth: true
                        text: Backend.scanModelLine
                        tracking: 0.14
                        wrapMode: Text.Wrap
                    }
                }

                PillButton {
                    objectName: "chooseBookButton"
                    visible: Backend.scanState === ""
                    variant: "strong"
                    tracking: 0.14
                    text: "Choose a book"
                    enabled: !Backend.loading
                    onClicked: page.chooseBook()
                }

                Flow {
                    Layout.fillWidth: true
                    visible: page.asking
                    spacing: 10

                    PillButton {
                        objectName: "readPagesButton"
                        variant: "strong"
                        tracking: 0.14
                        text: "Read the pages"
                        onClicked: Backend.readScannedPages()
                    }

                    PillButton {
                        objectName: "chooseAnotherButton"
                        text: "Choose another book"
                        onClicked: {
                            Backend.dismissScan()
                            page.chooseBook()
                        }
                    }
                }

                PillButton {
                    objectName: "cancelScanButton"
                    visible: page.scanning
                    text: "Cancel"
                    onClicked: Backend.cancelScan()
                }
            }
        }
    }

    SplitRow {
        Layout.fillWidth: true

        MonoLabel {
            objectName: "noBookLabel"
            Layout.fillWidth: true
            text: page.scanning ? Backend.scanFile : "NO BOOK YET"
        }

        MonoLabel {
            objectName: "engineLabel"
            Layout.maximumWidth: page.innerWidth
            text: Backend.engineLabel
            wrapMode: Text.Wrap
        }
    }

    FileDialog {
        id: fileDialog
        objectName: "bookFileDialog"
        title: "Choose a book"
        fileMode: FileDialog.OpenFile
        nameFilters: [
            "Books (*.epub *.pdf *.docx *.fb2 *.html *.htm *.xhtml *.txt)",
            "All files (*)"
        ]
        onAccepted: Backend.openBook(selectedFile)
    }
}
