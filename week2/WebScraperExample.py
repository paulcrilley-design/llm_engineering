# Brochure generator: give it a company name and web address, and it reads the
# relevant pages of the website and asks a model, through OpenRouter, to write a brochure.
# It can then suggest what that company could offer a potential client.
# Run it with:  uv run python WebScraperExample.py
#
# Lines starting with # are comments: notes for people, which Python ignores.
#
# "import" loads code that someone else has already written.
# json turns JSON text (a common data format) into Python lists and dictionaries.
import json
# os reads settings from the environment. sys lets the program stop with a message.
import os
import sys
# Tools that join and take apart web addresses.
from urllib.parse import urljoin, urlparse

# Gradio builds the web page you type into. "as gr" gives it a shorter name.
import gradio as gr
# requests downloads pages. It is used here to recognise download errors.
import requests
# Reads settings, such as your API key, from the .env file.
from dotenv import load_dotenv
# OpenRouter accepts the same requests as OpenAI, so OpenAI's library works with it.
# OpenAIError is what the library raises when something fails.
from openai import OpenAI, OpenAIError

# scraper.py, in this folder: one function gets a page's text, the other its links.
from scraper import fetch_website_contents, fetch_website_links

# Load .env. override=True means its values replace any already set on your computer.
load_dotenv(override=True)

# Which model to use. CAPITALS mean a setting that does not change.
MODEL = "openai/gpt-6-luna"
# The address requests are sent to: OpenRouter instead of OpenAI.
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# Your OpenRouter key, read from .env.
api_key = os.getenv("OPENROUTER_API_KEY")
# Stop if it is missing. Otherwise the library would look for your OpenAI key
# and send that to OpenRouter.
if not api_key:
    sys.exit("Add OPENROUTER_API_KEY to your .env file")
# The client: your connection to OpenRouter.
openrouter = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key)

# A system prompt tells the model its job. This one is for choosing links.
# Text between triple quotes is one string that runs over several lines.
# The example shows the model the exact shape of answer we want back.
link_system_prompt = """
You are provided with a list of links found on a webpage.
You are able to decide which of the links are relevant to include in a brochure about the company,
such as links to an About page, or a Company page, products, services, customers, news, or Careers/Jobs pages.
Include every relevant link. Do not include Terms of Service, Privacy, login or email links.
You should respond in JSON as in this example:

{
    "links": [
        {"type": "about page", "url": "https://full.url/goes/here/about"},
        {"type": "careers page", "url": "https://another.full.url/careers"}
    ]
}
"""

# The system prompt for the second job: writing the brochure.
brochure_system_prompt = """
You are an assistant that analyzes the contents of several relevant pages from a company website
and creates a short brochure about the company for prospective customers, investors and recruits.
Respond in markdown without code blocks.
Include details of company culture, customers and careers/jobs if you have the information.
"""

# The system prompt for the follow-up: finding business opportunities.
opportunity_system_prompt = """
You are a business development analyst. You are given website text from our company
and from a potential client. Identify business opportunities where our company's services
could help the client. For each opportunity give the client's need, the evidence for it from their website,
the service of ours that fits, and a suggested first step.
Only offer services that our website shows we provide. Label anything you infer as an assumption,
and do not invent facts, figures or contact names. If there is no good fit, say so.
Respond in markdown without code blocks.
"""


# Step 1: ask the model which links on the landing page are worth reading.
# "def" defines a function: a named set of steps that runs when it is called.
def select_relevant_links(url):
    # Get the page's links. dict.fromkeys removes repeats and keeps the order.
    # "\n".join puts them into one piece of text, one link per line.
    links = "\n".join(dict.fromkeys(fetch_website_links(url)))
    # The user prompt is the request itself. The f before the quotes means
    # {url} and {links} are replaced by their values.
    user_prompt = f"""
Here is the list of links on the website {url} -
Please decide which of these are relevant web links for a brochure about the company,
respond with the full https URL in JSON format.

Links (some might be relative links):

{links}
"""
    # Send both prompts to the model. This call costs money.
    response = openrouter.chat.completions.create(
        model=MODEL,
        # Answer straight away, without extra "thinking".
        reasoning_effort="none",
        messages=[
            {"role": "system", "content": link_system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        # Insist on a reply that is valid JSON.
        response_format={"type": "json_object"},
    )
    # Take the text of the first reply, convert it from JSON, and return its "links" list.
    return json.loads(response.choices[0].message.content)["links"]


# Step 2: collect the text of the landing page and of every chosen page.
def fetch_page_and_all_relevant_links(url):
    # Start with the landing page. More text is added to result below.
    result = f"## Landing Page:\n\n{fetch_website_contents(url)}\n## Relevant Links:\n"
    # A set of addresses already read, so no page is read twice.
    # rstrip("/") drops a final slash, so /about and /about/ count as the same.
    seen = {url.rstrip("/")}
    # Go through the chosen links one at a time.
    for link in select_relevant_links(url):
        # Turn a short link such as /about into a full address,
        # and cut off any #section on the end.
        full = urljoin(url, link["url"]).split("#")[0]
        # Skip anything that is not a web page (such as mailto:) or was already read.
        # "continue" jumps straight to the next link.
        if urlparse(full).scheme not in ("http", "https") or full.rstrip("/") in seen:
            continue
        # Remember this address.
        seen.add(full.rstrip("/"))
        # Try to read the page. If it fails, "except" skips it and carries on.
        # TypeError covers a page whose title is empty, which scraper.py cannot handle.
        try:
            contents = fetch_website_contents(full)
        except (requests.RequestException, TypeError):
            continue
        # Add a heading and the page's text. += means "add to the end".
        result += f"\n\n### Link: {link['type']}\n{contents}"
    # Hand the collected text back.
    return result


# Tidy a web address typed into a box.
def clean_url(url):
    # Remove accidental spaces at the start and end.
    url = url.strip()
    # gr.Error shows a message in the web page and stops.
    if not url:
        raise gr.Error("Please enter the landing page URL")
    # Add "https://" if you left it off.
    if "://" not in url:
        url = "https://" + url
    return url


# Send the two prompts to the model and show the reply as it is written.
def stream_reply(system_prompt, user_prompt):
    stream = openrouter.chat.completions.create(
        model=MODEL,
        reasoning_effort="none",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        # Send the reply in small pieces as it is written.
        stream=True,
    )
    # Collect the pieces, showing the text so far after each one.
    result = ""
    for chunk in stream:
        # delta.content is the new text. or "" covers a piece with no text.
        result += chunk.choices[0].delta.content or ""
        yield result


# Step 3: the function Gradio runs when you press "Create brochure".
def stream_brochure(company_name, url):
    url = clean_url(url)

    # "yield" sends a value to the screen and then carries on with the function.
    # (A function that uses yield is called a generator.)
    yield "Reading the website..."
    # Errors inside this block are dealt with by the except lines at the end.
    try:
        # Build the request. The call inside { } does steps 1 and 2.
        user_prompt = f"""
You are looking at a company called: {company_name}
Here are the contents of its landing page and other relevant pages;
use this information to build a short brochure of the company in markdown without code blocks.

{fetch_page_and_all_relevant_links(url)}
"""
        # Ask for the brochure. "yield from" passes on everything stream_reply yields.
        yield from stream_reply(brochure_system_prompt, user_prompt)
    # A page could not be downloaded. e holds the details.
    except requests.RequestException as e:
        raise gr.Error(f"Could not fetch {url}: {e}")
    # OpenRouter could not be reached or refused the request.
    except OpenAIError as e:
        raise gr.Error(f"OpenRouter returned an error: {e}")


# The follow-up: what could our company offer a potential client?
def stream_opportunities(company_name, url, client_url):
    url = clean_url(url)
    client_url = clean_url(client_url)

    yield "Reading both websites..."
    try:
        user_prompt = f"""
Our company is called: {company_name}

# Our company's website

{fetch_page_and_all_relevant_links(url)}

# The potential client's website

{fetch_page_and_all_relevant_links(client_url)}
"""
        yield from stream_reply(opportunity_system_prompt, user_prompt)
    except requests.RequestException as e:
        raise gr.Error(f"Could not fetch a website: {e}")
    except OpenAIError as e:
        raise gr.Error(f"OpenRouter returned an error: {e}")


# Describe the web page. Blocks lets us place boxes and buttons ourselves,
# from top to bottom, so both features can share the company boxes.
with gr.Blocks(title="Brochure Generator") as view:
    gr.Markdown("# Brochure Generator")
    name_box = gr.Textbox(label="Our company name:")
    url_box = gr.Textbox(label="Our landing page URL including http:// or https://")
    # Ready-made inputs you can click to fill in the two boxes.
    gr.Examples(
        examples=[
            ["openUI", "https://openui.social"],
            ["Edward Donner", "https://edwarddonner.com"],
        ],
        inputs=[name_box, url_box],
        # Do not run the examples in advance, which would cost money.
        cache_examples=False,
    )
    brochure_button = gr.Button("Create brochure", variant="primary")
    # Where the brochure appears, formatted from Markdown.
    brochure_output = gr.Markdown()

    gr.Markdown("## Business opportunities with a potential client")
    client_box = gr.Textbox(label="Potential client's landing page URL")
    client_button = gr.Button("Find opportunities", variant="primary")
    client_output = gr.Markdown()

    # When a button is clicked, run the function with the boxes' contents.
    brochure_button.click(stream_brochure, [name_box, url_box], brochure_output)
    client_button.click(
        stream_opportunities, [name_box, url_box, client_box], client_output
    )

# True only when you run this file directly, not when another file imports it.
if __name__ == "__main__":
    # Start the web server and open the page in your browser.
    view.launch(inbrowser=True)
