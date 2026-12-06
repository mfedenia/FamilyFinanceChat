# FamilyFinanceChat — Professor's Guide to Live Avatar Scenarios

This guide explains how to create, configure, and run **live voice + video avatar meetings** in Open WebUI for FIN 602 practice sessions and exams — **with no coding or server commands required**.

---

## 1. How It Works (At a Glance)

- Students stay inside **Open WebUI** and pick your scenario model just like a normal text chat.
- Clicking **"🎥 Talk to \<Scenario\> face to face"** (or the microphone icon under any reply) opens a live video call modal right inside Open WebUI.
- The avatar(s) automatically use:
  - Your model's **System Prompt** (personality, rules, boundaries)
  - Your model's attached **Knowledge Bases** (case data sheets, PDFs, benefit guides)
- Each completed turn is saved incrementally back into **that same Open WebUI chat** under the student's account (and finalized when the student clicks **End meeting** or closes the popup) — ready for the **Grading Dashboard** just like a text chat.

---

## 2. Setting Up a New Episode or Exam (4 Steps in Open WebUI)

> **One-time admin prerequisite:** Your technical admin has already installed the **Avatar banner** (Filter) and **Talk with avatar** (Action) functions in Open WebUI. You do **not** need to repeat that for new episodes.

### Step 1 — Upload Case Materials *(optional)*
1. In Open WebUI, open **Workspace → Knowledge → + Create Knowledge**.
2. Name the collection (e.g., `2026 Exam Case — Rivera Family`).
3. Upload the case PDFs, data sheets, or markdown files and wait for processing to finish.

### Step 2 — Create the Scenario Model
1. Open **Workspace → Models → + New Model**.
2. **Name:** Enter the student-facing title (e.g., `Exam Case 2: The Rivera Family`).
3. **Base Model:** Select **`gpt-6-luna`** (recommended default).
4. **System Prompt:** Paste your role-play prompt describing the client(s), their background, goals, and rules.
5. **Knowledge:** Click **Select Knowledge** and attach the Knowledge Base(s) from Step 1.

### Step 3 — Enable Avatar Mode
Scroll down in the Model Editor:
1. Under **Filters**, check **`Avatar banner`**.
2. Under **Actions**, check **`Talk with avatar`**.

### Step 4 — Set Exam Visibility & Save
1. Under **Visibility / Access**:
   - Keep the model **Private** while drafting and testing.
   - Switch to **Public** (or your course student group) when the exam opens.
   - *(Students cannot bypass visibility settings — the avatar server checks Open WebUI permissions before starting any call.)*
2. Click **Save**.

Within **60 seconds**, the system automatically adds a one-click **"🎥 Talk to \<Model Name\> face to face"** starter card to the model's blank New Chat screen. *(Refresh your browser once if you don't see it immediately.)*

---

## 3. Controlling the Number of Avatars (1, 2, or More)

By default, the system reads your System Prompt and automatically detects how many clients are in the meeting (e.g., 1 solo client or 2 spouses). The result is cached so all students in an exam start quickly with the exact same cast.

If you want **explicit control** over how many avatars appear — without relying on auto-detection — use any of these three options:

### Option A — Set the Exact Count Only *(simplest)*
Add a tag in the model's **Tags** field:
- `avatars:1` (solo client)
- `avatars:2` (couple / two clients)

*(Alternatively, put `AVATARS: 1` or `AVATARS: 2` on its own line in the System Prompt or Description.)*

### Option B — Set Exact Names & Genders *(recommended for exams)*
Put a single line at the top of your **System Prompt** (or **Description**):

```text
AVATARS: Tony (male), Antonella (female)
```
or for a solo client:
```text
AVATARS: Dr. Elena Vance (female)
```

- That line is automatically stripped out before the AI sees the prompt.
- It skips LLM auto-extraction completely (**100% deterministic**, zero startup delay).
- Every character automatically receives the full System Prompt plus all attached Knowledge Bases.

### Option C — Full Custom Control *(specific faces, voices, or per-character prompts)*
Paste an invisible HTML comment anywhere in your **System Prompt**:

```html
<!-- avatar-config
{
  "title": "The Rivera Family",
  "sharedTopics": "selling the bakery, retirement timeline, estate planning",
  "characters": [
    {
      "id": "carlos",
      "name": "Carlos",
      "fullName": "Carlos Rivera",
      "role": "husband",
      "gender": "male",
      "topics": "bakery finances, business valuation, taxes"
    },
    {
      "id": "sofia",
      "name": "Sofia",
      "fullName": "Sofia Rivera",
      "role": "wife",
      "gender": "female",
      "topics": "healthcare, retirement lifestyle, risk tolerance"
    }
  ]
}
-->
```
- You can also add `"avatarId"` (LiveAvatar ID), `"voice"` (OpenAI voice name such as `cedar`, `marin`, `ash`, `coral`, `sage`), or a dedicated `"persona"` string to any character.
- If you omit `"persona"`, that character inherits the model's full System Prompt.

> **Exam Tip on Avatar Count:** We recommend **1 or 2 avatars** per exam scenario. Two-person couple meetings use fast turn-taking (`gpt-6-luna` + name detection). Using 3–4 avatars is supported by the app (`MAX_CHARACTERS_PER_SESSION=4`), but requires describing all 3–4 characters in your prompt (or naming them with `AVATARS: ...`) and depends on your LiveAvatar account's concurrent stream allowance.

---

## 4. Changing an Episode Later

- **Editing the System Prompt or Knowledge Base:** Takes effect on the **very next** avatar meeting — no server restart required.
- **Changing the avatar count (e.g., 1 → 2 or 2 → 3):** Immediately invalidates the cache and applies on the next meeting.
  - If you increase from 2 → 3 using only a count tag (`avatars:3`), make sure your System Prompt actually describes a 3rd person — or name all 3 explicitly with `AVATARS: Name1 (male), Name2 (female), Name3 (male)`.
- Any student call already in progress finishes uninterrupted.

---

## 5. How Knowledge & Retrieval (RAG) Work

1. **Startup preload:** At meeting start, the server loads the attached Open WebUI Knowledge Base files directly into the client's working memory (up to 32,000 characters).
2. **Live lookup during the call:** When a student asks for specific numbers, policies, or details from larger documents (e.g., benefits guides or long PDFs), the avatar searches the attached Knowledge Bases in real time.
3. **Exam-safe fallback:** If Open WebUI's external search/reranker is ever rate-limited or returns empty results during a high-traffic exam, the server automatically searches the full text of the attached Knowledge Base files locally in memory (<5 ms) so the avatar stays grounded in your case files and never hallucinates.

### Prompt Writing Tips for Voice + Text
- Write clear **data boundaries** (e.g., *"Answer from your case records; if a fact is not in your records, say you'll need to check at home — never guess"*).
- Keep replies concise (**1–3 short spoken sentences** work best in voice; avoid asking the model to output markdown tables or bullet lists).
- Avoid rules like *"stay silent until..."* that might make a voice model hesitate — the avatar server already manages turn-taking between multiple speakers.

---

## 6. Exam Safety, Security & Grading Guardrails

| Safeguard | Behavior |
|---|---|
| **Login required** | Only signed-in Open WebUI users can start an avatar meeting (`401` otherwise). |
| **Hidden exam protection** | Students can only launch models they are permitted to see in Open WebUI (`403` for Private/unreleased exams). |
| **One live session per student** | If a student refreshes or opens a second tab, their prior session is cleanly closed and saved automatically (no lockout, no double billing). |
| **Duration cap** | Meetings automatically warn at **28 minutes** and end + save at **30 minutes** (configurable by admin). |
| **Idle protection** | Abandoned tabs with no microphone stream for **2 minutes** are automatically closed and saved. |
| **Transcript durability** | Completed turns are saved incrementally throughout the call into the student's Open WebUI chat (with automatic retries on transient errors) **and** checkpointed atomically to a local JSON backup on the server, so transcripts survive both disconnects and unexpected crashes. |
| **Audio privacy** | Only text transcripts are stored; student audio is never saved to disk. |

---

## 7. Pre-Exam Testing Checklist

Before opening an exam to students:
1. Keep the model **Private**, open a **New Chat** with it, and click **"🎥 Talk to \<Name\> face to face"**.
2. Confirm the expected number of avatar tiles appear and the lead client greets you naturally.
3. Ask **2–3 specific factual questions** from your attached Knowledge Base (e.g., an account balance, policy number, or family detail) and verify the avatar answers accurately.
4. For 2-avatar scenarios, test addressing each spouse by name (e.g., *"Antonella, how do you feel about risk?"*).
5. Click **End meeting**, verify the transcript appears in your Open WebUI chat sidebar, and check that the **Grading Dashboard** can extract it.
6. Switch the model visibility to **Public** (or your course group) when ready for students.

### Quick Student Instructions (Copy-Paste for Canvas / Exam Prompt)
- **Use headphones** so the AI clients don't hear their own voices through your speakers.
- **Allow microphone access** when your browser asks.
- **To address a specific spouse**, say their name (e.g., *"Tony, tell me about your pension"*).
- **When finished**, click **End meeting** (or the **×** button) and wait 1–2 seconds for your transcript to save into your Open WebUI chat.
