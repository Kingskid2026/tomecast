// Chapters: the cover and summary, the skip switches, and a spec table of sections
// (Chapters.dc.html). Narrow windows drop the word count and the meter from the rows.
// A PDF also gets "Read complex layouts with AI" among the switches, with its note under
// them (the maintainer's design 3A, layout-A.html).
import QtQuick
import QtQuick.Layouts
import TomecastNative
import ".."
import "../components"

ScreenPage {
    id: page

    // With nothing ticked the backend says "NO AUDIO" (and "NOTHING TO MAKE").
    readonly property bool nothingSelected: Backend.selectionSummary.audio === "NO AUDIO"
                                            || Backend.selectionSummary.make === "NOTHING TO MAKE"
    readonly property string coverDescription: "Cover of " + Backend.bookTitle + ", shown as dots"

    objectName: "chaptersScreen"
    designHeight: 980
    Accessible.role: Accessible.Pane
    Accessible.name: "Chapters"

    Header {
        Layout.fillWidth: true
        title: "Chapters"

        PillButton {
            objectName: "chaptersBackButton"
            text: "Back"
            onClicked: Backend.goTo("drop")
        }

        PillButton {
            objectName: "chooseVoiceButton"
            variant: "filled"
            text: "Choose a voice"
            // It waits for the AI layout pass, which may rebuild the rows.
            enabled: !page.nothingSelected && !Backend.aiLayoutBusy
            onClicked: Backend.goTo("voice")
        }
    }

    GridLayout {
        id: body
        readonly property bool sideBySide: page.innerWidth >= 240 + Theme.columnGap + 560

        Layout.fillWidth: true
        columns: sideBySide ? 2 : 1
        columnSpacing: Theme.columnGap
        rowSpacing: Theme.columnGap

        // The book: cover, title, author and what's selected.
        ColumnLayout {
            Layout.alignment: Qt.AlignTop
            Layout.fillWidth: !body.sideBySide
            Layout.preferredWidth: 240
            Layout.maximumWidth: 260
            spacing: 16

            DotImage {
                objectName: "chaptersCover"
                visible: Backend.coverSource !== ""
                source: Backend.coverSource
                displayWidth: 240
                placeholderHeight: 331
                description: page.coverDescription
            }

            ColumnLayout {
                Layout.fillWidth: true
                spacing: 4

                Text {
                    objectName: "bookTitle"
                    Layout.fillWidth: true
                    text: Backend.bookTitle
                    color: Theme.text
                    font.family: Theme.sans
                    font.pixelSize: 20
                    font.weight: Font.Medium
                    lineHeightMode: Text.FixedHeight
                    lineHeight: 26
                    wrapMode: Text.Wrap
                    textFormat: Text.PlainText
                }

                Text {
                    objectName: "bookAuthors"
                    Layout.fillWidth: true
                    text: Backend.bookAuthors
                    color: Theme.muted
                    font.family: Theme.sans
                    font.pixelSize: 15
                    wrapMode: Text.Wrap
                    textFormat: Text.PlainText
                }
            }

            ColumnLayout {
                objectName: "selectionSummary"
                Layout.fillWidth: true
                spacing: 6

                Repeater {
                    model: ["sections", "words", "audio", "make"]
                    delegate: MonoLabel {
                        required property string modelData
                        objectName: "summary_" + modelData
                        Layout.fillWidth: true
                        text: Backend.selectionSummary[modelData] || ""
                        tracking: 0.1
                        wrapMode: Text.Wrap
                    }
                }
            }
        }

        // The switches and the table.
        ColumnLayout {
            Layout.alignment: Qt.AlignTop
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            spacing: 20

            // The mockup's switches wrap with gaps of 10 px between rows and 24 px between
            // switches. A Flow has one spacing, so each switch sits in a slot 14 px wider.
            Flow {
                id: switches
                readonly property int extraGap: 14

                objectName: "skipSwitches"
                Layout.fillWidth: true
                spacing: 10

                Item {
                    // Only books with pages (PDF) have page numbers.
                    visible: Backend.bookHasPages
                    implicitWidth: skipPageNumbers.implicitWidth + switches.extraGap
                    implicitHeight: skipPageNumbers.implicitHeight

                    CheckRow {
                        id: skipPageNumbers
                        objectName: "skipPageNumbersSwitch"
                        text: "Skip page numbers"
                        checked: Backend.skipPageNumbers
                        onClicked: Backend.setSkipPageNumbers(!Backend.skipPageNumbers)
                    }
                }

                Item {
                    implicitWidth: skipFrontMatter.implicitWidth + switches.extraGap
                    implicitHeight: skipFrontMatter.implicitHeight

                    CheckRow {
                        id: skipFrontMatter
                        objectName: "skipFrontMatterSwitch"
                        text: "Skip front matter"
                        checked: Backend.skipFrontMatter
                        onClicked: Backend.setSkipFrontMatter(!Backend.skipFrontMatter)
                    }
                }

                Item {
                    implicitWidth: footnotesAtEnd.implicitWidth + switches.extraGap
                    implicitHeight: footnotesAtEnd.implicitHeight

                    CheckRow {
                        id: footnotesAtEnd
                        objectName: "footnotesAtEndSwitch"
                        text: "Read footnotes at chapter end"
                        checked: Backend.footnotesAtEnd
                        onClicked: Backend.setFootnotesAtEnd(!Backend.footnotesAtEnd)
                    }
                }

                CheckRow {
                    // Only PDFs: the AI layout pass reads pages. Its note (below) gives the
                    // model, its size and its licence, so ticking it is the consent.
                    objectName: "aiLayoutSwitch"
                    visible: Backend.bookHasPages
                    text: "Read complex layouts with AI"
                    checked: Backend.aiLayout
                    onClicked: Backend.setAiLayout(!Backend.aiLayout)
                }
            }

            // The AI layout pass's note, 6 px under the switches (the mockup's margin-top of
            // -14 px against the column's 20): what it is, then how far it has got (in the
            // text colour, with a dot per page and Stop), then what it found.
            ColumnLayout {
                id: layoutStatus
                objectName: "aiLayoutStatus"
                Layout.fillWidth: true
                Layout.topMargin: -14
                visible: Backend.bookHasPages && Backend.aiLayoutNote !== ""
                spacing: 8

                MonoLabel {
                    objectName: "aiLayoutNote"
                    Layout.fillWidth: true
                    text: Backend.aiLayoutNote
                    color: Backend.aiLayoutBusy ? Theme.text : Theme.muted
                    size: 11
                    wrapMode: Text.Wrap
                }

                RowLayout {
                    objectName: "aiLayoutProgress"
                    Layout.fillWidth: true
                    visible: Backend.aiLayoutBusy
                    spacing: 16

                    // One dot per page, in the room Stop leaves, up to 560 px (70 to a row),
                    // as the mockup's dots (flex: 1, max-width: 560px).
                    SentenceGrid {
                        objectName: "aiLayoutDots"
                        Layout.alignment: Qt.AlignTop
                        Layout.topMargin: 4
                        Layout.fillWidth: true
                        Layout.minimumWidth: pitch
                        Layout.preferredWidth: 560
                        Layout.maximumWidth: 560
                        Layout.preferredHeight: implicitHeight
                        availableWidth: width
                        total: Backend.aiLayoutPages
                        done: Backend.aiLayoutPagesDone
                        Accessible.name: Backend.aiLayoutPagesDone + " of "
                                         + Backend.aiLayoutPages + " pages read"
                    }

                    TagButton {
                        objectName: "aiLayoutStop"
                        Layout.alignment: Qt.AlignTop
                        plain: true
                        text: "Stop"
                        Accessible.name: "Stop reading the layout"
                        onClicked: Backend.stopAiLayout()
                    }
                }
            }

            ColumnLayout {
                Layout.fillWidth: true
                spacing: 0

                Rectangle {
                    Layout.fillWidth: true
                    implicitHeight: 1
                    color: Theme.line
                }

                ListView {
                    objectName: "chapterList"
                    Layout.fillWidth: true
                    implicitHeight: contentHeight
                    interactive: false
                    model: Backend.chapters
                    keyNavigationEnabled: false
                    Accessible.role: Accessible.List
                    Accessible.name: "Sections of the book"
                    delegate: ChapterRow {
                        width: ListView.view.width
                        narrow: page.narrow
                    }
                }
            }
        }
    }

    // Spare height stays at the bottom.
    Item { Layout.fillHeight: true; Layout.topMargin: -page.sectionGap }
}
