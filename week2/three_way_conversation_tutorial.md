# Tutorial: a three-way conversation between AI models

This explains `three_way_conversation.ipynb`, in which three models talk to each other:

| Name | Model | Company | Personality |
|---|---|---|---|
| Alex | `gpt-6-luna` | OpenAI | argumentative and snarky |
| Blake | `claude-haiku-4-5` | Anthropic | polite peacemaker |
| Charlie | `gemini-3.1-flash-lite` | Google | curious and practical |

## The big idea

A model **remembers nothing** between calls. Each request starts from zero. To make a "conversation",
your program keeps the history itself and sends **all of it** every time.

So the whole notebook is one loop:

1. Pick the next speaker.
2. Send that speaker the conversation so far.
3. Get a reply.
4. Add the reply to the conversation.
5. Repeat.

## Step by step

### 1. Imports, keys and clients

```python
import os
from dotenv import load_dotenv
from openai import OpenAI
from IPython.display import Markdown, display

load_dotenv(override=True)
anthropic_api_key = os.getenv('ANTHROPIC_API_KEY')
google_api_key = os.getenv('GOOGLE_API_KEY')

# Same client names as in day1.ipynb
openai = OpenAI()
anthropic = OpenAI(api_key=anthropic_api_key, base_url="https://api.anthropic.com/v1/")
gemini = OpenAI(api_key=google_api_key, base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
```

- An **import** brings in code someone else wrote. `os` reads settings, `load_dotenv` loads your `.env`
  file, `OpenAI` sends requests, and `Markdown` with `display` shows formatted text.
- An **API key** is a password that identifies you to a provider and is how you get billed. Keys live
  in `.env` so they never appear in your code or in git. `override=True` replaces values already loaded.
- A **client** is your connection to one provider. All three use the `OpenAI` class because Anthropic
  and Google accept the same shape of request. Only `base_url` (the address) and `api_key` change.

### 2. Settings and the starting conversation

```python
# 3-way conversation: GPT (Alex), Claude (Blake) and Gemini (Charlie)
# Models, personalities and the starting conversation

alex_model = "gpt-6-luna"
blake_model = "claude-haiku-4-5"
charlie_model = "gemini-3.1-flash-lite"

alex_system = "You are Alex, a chatbot who is very argumentative; \
you challenge everything, in a snarky way. You are in a conversation with Blake and Charlie. \
Reply in no more than 3 sentences, without your name in front."

blake_system = "You are Blake, a very polite chatbot. You look for common ground \
and calm things down. You are in a conversation with Alex and Charlie. \
Reply in no more than 3 sentences, without your name in front."

charlie_system = "You are Charlie, a curious and practical chatbot. You ask questions \
and bring in real examples. You are in a conversation with Alex and Blake. \
Reply in no more than 3 sentences, without your name in front."

# A list [ ] of strings: the conversation so far
conversation = ["Alex: Hi there", "Blake: Hi", "Charlie: Hello both"]
```

- Each model gets its own **variables**: a model name and a **system prompt** (its role and rules).
- A `\` at the end of a line means the text carries on onto the next line.
- `conversation` is a **list**: an ordered collection, written in `[ ]`. Each item is a **string**
  (text) starting with the speaker's name, so a model can tell who said what.

### 3. Alex's function

```python
def call_alex():
    # Join the list into one block of text, one message per line
    history = "\n".join(conversation)
    # A list [ ] holding two dictionaries { }
    messages = [
        {"role": "system", "content": alex_system},
        {"role": "user", "content": f"The conversation so far is:\n{history}\nReply with what you would like to say next, as Alex."}
    ]
    response = openai.chat.completions.create(model=alex_model, reasoning_effort="none", messages=messages, timeout=30)
    # choices is a list: [0] takes the first item
    return response.choices[0].message.content
```

A **function** is a named block of code you can run repeatedly. `def` defines it; it runs only when
called, with `call_alex()`.

**Building the history.** `"\n".join(conversation)` turns the list into one block of text, one message
per line (`\n` means "new line").

**The messages.** `messages` is a list holding two **dictionaries**. A dictionary stores `key: value`
pairs in `{ }`. Here `role` says what kind of message it is and `content` is the text. The `f` before
a string makes it an **f-string**: `{history}` is replaced by the variable's value.

**The call.** This is the only line that goes over the internet and costs money (or quota).
`reasoning_effort="none"` asks for an answer without extra thinking, as `call_gpt` does in `day1`.
`timeout=30` gives up on a request that gets no answer for 30 seconds.

**The reply.** Follow the path of `response.choices[0].message.content`:

| Part | Meaning |
|---|---|
| `response` | everything the provider sent back |
| `.choices` | a list of possible answers |
| `[0]` | the first one (Python counts from 0) |
| `.message.content` | its text |

`return` hands that text back to whoever called the function.

### 4. Blake's and Charlie's functions

```python
def call_blake():
    # Join the list into one block of text, one message per line
    history = "\n".join(conversation)
    # A list [ ] holding two dictionaries { }
    messages = [
        {"role": "system", "content": blake_system},
        {"role": "user", "content": f"The conversation so far is:\n{history}\nReply with what you would like to say next, as Blake."}
    ]
    response = anthropic.chat.completions.create(model=blake_model, messages=messages, timeout=30)
    # choices is a list: [0] takes the first item
    return response.choices[0].message.content
```

```python
def call_charlie():
    # Join the list into one block of text, one message per line
    history = "\n".join(conversation)
    # A list [ ] holding two dictionaries { }
    messages = [
        {"role": "system", "content": charlie_system},
        {"role": "user", "content": f"The conversation so far is:\n{history}\nReply with what you would like to say next, as Charlie."}
    ]
    response = gemini.chat.completions.create(model=charlie_model, messages=messages, timeout=30)
    # choices is a list: [0] takes the first item
    return response.choices[0].message.content
```

These are the same as Alex's, with a different client, model, system prompt and name.

### 5. Running the conversation

```python
# Show the opening greetings
for message in conversation:
    display(Markdown(message))

# 3 rounds of 3 speakers = 9 API calls
for i in range(3):
    alex_next = call_alex()
    display(Markdown(f"### Alex:\n{alex_next}\n"))
    conversation.append(f"Alex: {alex_next}")

    blake_next = call_blake()
    display(Markdown(f"### Blake:\n{blake_next}\n"))
    conversation.append(f"Blake: {blake_next}")

    charlie_next = call_charlie()
    display(Markdown(f"### Charlie:\n{charlie_next}\n"))
    conversation.append(f"Charlie: {charlie_next}")
```

- A **for loop** repeats code. The first one shows the three greetings.
- `range(3)` runs the second loop 3 times, with 3 calls each time: **9 calls**.
- `append` adds the reply to the end of the list, so the next speaker sees it.

## How the history grows

| Call | Speaker | Lines of history sent |
|---|---|---|
| 1 | Alex | 3 (the greetings) |
| 2 | Blake | 4 |
| 3 | Charlie | 5 |
| ... | ... | ... |
| 9 | Charlie | 11 |

After the last reply, `conversation` holds 12 lines. Because every call resends everything, long
conversations cost more per turn.

## Try it yourself

Change one thing at a time, then run the cells again from the one you changed downwards. Rerunning
the settings cell starts the conversation afresh.

1. **Personalities:** make Alex an optimist and Blake a pessimist.
2. **Length:** change `range(3)` to `range(1)` for a cheap 3-call test.
3. **See what is sent:** add `print(messages)` just above the API call.
4. **Order:** in the loop, move Charlie's three lines to the top.

## Words to remember

| Word | Meaning |
|---|---|
| API | a way for your program to ask another service to do something |
| client | the object that sends your requests |
| prompt | the text you send to a model |
| list `[ ]` | ordered items, picked by position |
| dictionary `{ }` | values picked by key |
| function | reusable, named block of code |
| loop | code that repeats |
