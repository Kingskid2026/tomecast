// Chapters: the cover and summary, the skip switches, and a spec table of sections
// (Chapters.dc.html). Narrow windows drop the word count and the meter from the rows.
// A PDF also gets "Read complex layouts with AI" among the switches, with its note under
// them (the maintainer's design 3A, layout-A.html). "Tidy up with AI" is one more switch,
// with its consent, progress and the lines it left out under them (design 1A,
// mockups/0.3.0/ai-pass-A.html).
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

    // The list of lines the AI pass left out shows the 8 most frequent until "Show all", as
    // the Names table does.
    readonly property int aiFirstRows: 8
    property bool aiShowAll: false
    readonly property int aiShownCount: aiShowAll ? Backend.aiLeftOut.length
                                                  : Math.min(aiFirstRows, Backend.aiLeftOut.length)
    // "Show all" counts the lines left out, as the heading above it does, not the rows: a row
    // is one line left out in many places.
    readonly property int aiLeftOutLines: {
        let total = 0
        for (let i = 0; i < Backend.aiLeftOut.length; ++i)
            total += Backend.aiLeftOut[i].lines || 0
        return total
    }

    objectName: "chaptersScreen"
    designHeight: 980

    // One group of lines the AI pass left out: the line, how many times, where, and Restore
    // (or, once put back, Leave out). In a narrow window the "where" column goes.
    component AiLeftOutRow: Item {
        id: leftRow

        required property int index
        readonly property var group: Backend.aiLeftOut[index] || ({})
        readonly property bool back: group.back === true

        objectName: "aiLeftOutRow" + index
        // 48 px plus the 1 px rule under it.
        implicitHeight: Math.max(49, rowCells.implicitHeight + 1)

        RowLayout {
            id: rowCells
            width: parent.width
            height: 48
            spacing: page.narrow ? 10 : 12

            Text {
                objectName: "aiLeftOutText" + leftRow.index
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                text: leftRow.group.text || ""
                color: leftRow.back ? Theme.text : Theme.muted
                font.family: Theme.sans
                font.pixelSize: 15
                elide: Text.ElideRight
                maximumLineCount: 1
                textFormat: Text.PlainText
            }

            MonoLabel {
                Layout.preferredWidth: page.narrow ? 34 : 44
                text: leftRow.group.count || ""
                tracking: 0
            }

            MonoLabel {
                visible: !page.narrow
                Layout.preferredWidth: 190
                size: 10
                text: leftRow.group.where || ""
                elide: Text.ElideRight
            }

            TagButton {
                objectName: "aiRestore" + leftRow.index
                plain: true
                strongText: leftRow.back
                text: leftRow.back ? "Leave out" : "Restore"
                Accessible.name: (leftRow.back ? "Leave out " : "Restore ") + (leftRow.group.text || "")
                onClicked: leftRow.back ? Backend.leaveOutAiLine(leftRow.index)
                                        : Backend.restoreAiLine(leftRow.index)
            }
        }

        Rectangle {
            y: 48
            width: leftRow.width
            height: 1
            color: Theme.line
        }
    }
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
            // It waits for the AI layout pass, which may rebuild the rows, and while the AI
            // cleanup pass works (mockup ai-pass-A, state 3).
            enabled: !page.nothingSelected && !Backend.aiLayoutBusy
                     && Backend.aiStep !== "working"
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

                Item {
                    // Only PDFs: the AI layout pass reads pages. Its note (below) gives the
                    // model, its size and its licence, so ticking it is the consent.
                    visible: Backend.bookHasPages
                    implicitWidth: aiLayoutSwitch.implicitWidth + switches.extraGap
                    implicitHeight: aiLayoutSwitch.implicitHeight

                    CheckRow {
                        id: aiLayoutSwitch
                        objectName: "aiLayoutSwitch"
                        text: "Read complex layouts with AI"
                        checked: Backend.aiLayout
                        onClicked: Backend.setAiLayout(!Backend.aiLayout)
                    }
                }

                CheckRow {
                    objectName: "aiCleanupSwitch"
                    text: "Tidy up with AI"
                    checked: Backend.aiCleanup
                    onClicked: Backend.setAiCleanup(!Backend.aiCleanup)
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

            // Under the switches (the mockup's 6 px gap, from its -14 px margin): what "Tidy up
            // with AI" does, its consent, its progress, or what it left out (ai-pass-A, 1A).
            MonoLabel {
                objectName: "aiNote"
                visible: Backend.aiStep === "off"
                Layout.fillWidth: true
                Layout.topMargin: -14
                text: Backend.aiNote
                wrapMode: Text.Wrap
            }

            ColumnLayout {
                objectName: "aiConsent"
                visible: Backend.aiStep === "consent"
                Layout.fillWidth: true
                Layout.maximumWidth: 660
                Layout.topMargin: -14 + 6
                spacing: 14

                Text {
                    objectName: "aiExplanation"
                    Layout.fillWidth: true
                    Layout.maximumWidth: 620
                    text: Backend.aiExplanation
                    color: Theme.muted
                    font.family: Theme.sans
                    font.pixelSize: 15
                    lineHeightMode: Text.FixedHeight
                    lineHeight: 24
                    wrapMode: Text.Wrap
                    textFormat: Text.PlainText
                }

                ColumnLayout {
                    Layout.fillWidth: true
                    spacing: 6

                    MonoLabel {
                        objectName: "aiModelLine"
                        Layout.fillWidth: true
                        text: Backend.aiModelLine
                        wrapMode: Text.Wrap
                    }

                    MonoLabel {
                        objectName: "aiLicenceLine"
                        Layout.fillWidth: true
                        text: Backend.aiLicenceLine
                        wrapMode: Text.Wrap
                    }
                }

                Flow {
                    Layout.fillWidth: true
                    Layout.topMargin: 4
                    spacing: 10

                    PillButton {
                        objectName: "aiDownloadButton"
                        variant: "strong"
                        tracking: 0.14
                        text: "Download and tidy up"
                        onClicked: Backend.acceptAiDownload()
                    }

                    PillButton {
                        objectName: "aiLicenceButton"
                        text: "Read the licence"
                        onClicked: Backend.openAiLicence()
                    }

                    PillButton {
                        objectName: "aiNotNowButton"
                        text: "Not now"
                        onClicked: Backend.setAiCleanup(false)
                    }
                }
            }

            ColumnLayout {
                objectName: "aiProgress"
                visible: Backend.aiStep === "working"
                Layout.fillWidth: true
                Layout.topMargin: -14
                spacing: 6

                MonoLabel {
                    objectName: "aiProgressLabel"
                    Layout.fillWidth: true
                    text: Backend.aiProgressLabel
                    color: Theme.text
                    wrapMode: Text.Wrap
                }

                // The dots, then Stop. Plain positioning, not a RowLayout: the dots' width follows
                // the row's, and they wrap when a long book has more dots than fit.
                Item {
                    Layout.fillWidth: true
                    implicitHeight: Math.max(aiDots.height, aiStop.implicitHeight)

                    // One dot per chapter: done, the one being read (the accent), waiting.
                    DotMeter {
                        id: aiDots
                        objectName: "aiDots"
                        anchors.verticalCenter: parent.verticalCenter
                        width: Math.max(0, Math.min(implicitWidth,
                                                    parent.width - 16 - aiStop.implicitWidth))
                        count: Backend.aiChaptersTotal
                        lit: Backend.aiChaptersDone
                        colorAt: function(index) {
                            if (index < Backend.aiChaptersDone)
                                return Theme.text
                            return index === Backend.aiChaptersDone ? Theme.accent : Theme.wait
                        }
                        Accessible.name: "Chapter " + Math.min(Backend.aiChaptersDone + 1,
                                                                Backend.aiChaptersTotal)
                                         + " of " + Backend.aiChaptersTotal
                    }

                    TagButton {
                        id: aiStop
                        objectName: "aiStopButton"
                        x: aiDots.width + 16
                        anchors.verticalCenter: parent.verticalCenter
                        plain: true
                        text: "Stop"
                        Accessible.name: "Stop the AI pass"
                        onClicked: Backend.stopAiCleanup()
                    }
                }
            }

            ColumnLayout {
                objectName: "aiLeftOut"
                visible: Backend.aiStep === "done"
                Layout.fillWidth: true
                Layout.topMargin: -14
                Layout.bottomMargin: 8
                spacing: 10

                // The heading and Hide, wrapping like the mockup's .lhead.
                Flow {
                    Layout.fillWidth: true
                    spacing: 10

                    // Hide goes to the next line when both don't fit; the heading wraps if it
                    // still doesn't.
                    Item {
                        readonly property bool fits: aiLeftOutMetrics.advanceWidth + 10
                                                     + aiHide.implicitWidth <= parent.width
                        width: fits ? parent.width - 10 - aiHide.implicitWidth : parent.width
                        height: Math.max(aiLeftOutLabel.implicitHeight, aiHide.implicitHeight)

                        MonoLabel {
                            id: aiLeftOutLabel
                            objectName: "aiLeftOutLabel"
                            anchors.verticalCenter: parent.verticalCenter
                            width: parent.width
                            text: Backend.aiLeftOutLabel
                            tracking: 0.14
                            wrapMode: Text.Wrap
                        }

                        TextMetrics {
                            id: aiLeftOutMetrics
                            font: aiLeftOutLabel.font
                            text: aiLeftOutLabel.text
                        }
                    }

                    TagButton {
                        id: aiHide
                        objectName: "aiHideButton"
                        text: Backend.aiListShown ? "Hide" : "Show"
                        Accessible.name: Backend.aiListShown ? "Hide the lines the AI pass left out"
                                                             : "Show the lines the AI pass left out"
                        onClicked: Backend.setAiListShown(!Backend.aiListShown)
                    }
                }

                ColumnLayout {
                    visible: Backend.aiListShown
                    Layout.fillWidth: true
                    spacing: 0

                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: 1
                        color: Theme.line
                    }

                    Repeater {
                        model: page.aiShownCount
                        delegate: AiLeftOutRow {
                            Layout.fillWidth: true
                        }
                    }

                    PillButton {
                        objectName: "aiShowAll"
                        visible: Backend.aiLeftOut.length > page.aiFirstRows
                        Layout.topMargin: 14
                        text: page.aiShowAll ? "Show fewer"
                                             : "Show all " + page.aiLeftOutLines + " lines"
                        onClicked: page.aiShowAll = !page.aiShowAll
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
