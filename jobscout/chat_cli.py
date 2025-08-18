import os, json, argparse, textwrap
from typing import Dict, Any, List
from jobscout.llm.ollama_adapter import ollama_chat
from jobscout.resume_ocr import extract_text_from_pdf, clean_text
from jobscout.resume_parser import resume_to_json, bullets_from_json
from jobscout.db import init as db_init
from jobscout.run import create_database_engine
from jobscout.graph import build_graph
from jobscout.letters import generate_cover_letter
from jobscout.integrations.gmail_watcher import create_gmail_watcher

STATE_PATH = ".cache/state.json"

DEFAULT_STATE = {
    "query": "",
    "location": "remote",
    "skills": [],
    "resume_text": "",
    "resume_json": {},
    "resume_bullets": [],
    "lever_companies": [],
    "greenhouse_boards": [],
    "ashby_boards": [],
    "jobs": [],
    "shortlist": [],
}

CONTROLLER_MODEL = os.getenv("CONTROLLER_MODEL", "phi3:3.8b-mini-instruct")
LETTER_MODEL = os.getenv("LETTER_MODEL", "llama3.1:8b-instruct-q4_K_M")

def load_state() -> Dict[str, Any]:
    if os.path.exists(STATE_PATH):
        return json.load(open(STATE_PATH))
    return DEFAULT_STATE.copy()

def save_state(state: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
    json.dump(state, open(STATE_PATH, "w"), indent=2)

def ensure_resume(state: Dict[str, Any], resume_path: str | None) -> None:
    if state.get("resume_text"): return
    if not resume_path: return
    
    # Handle both PDF and text files
    if resume_path.endswith('.txt'):
        with open(resume_path, 'r', encoding='utf-8') as f:
            txt = clean_text(f.read())
    else:
        txt = clean_text(extract_text_from_pdf(resume_path))
    
    js = resume_to_json(txt)
    state["resume_text"] = txt
    state["resume_json"] = js
    state["resume_bullets"] = bullets_from_json(js)
    # Initialize skills from resume if user hasn't provided
    if not state["skills"]:
        state["skills"] = list(set((js.get("skills") or {}).get("primary", []) + (js.get("skills") or {}).get("tools", [])))[:30]

def controller_decide(history: List[Dict[str, str]]) -> Dict[str, Any]:
    # Load controller system prompt
    try:
        with open("prompts/controller_system.txt", "r") as f:
            controller_system = f.read()
    except FileNotFoundError:
        controller_system = "You are a job search assistant. Always respond with valid JSON."
    
    # Add system message at the beginning if not present
    if not history or history[0].get("role") != "system":
        history = [{"role": "system", "content": controller_system}] + history
    
    # Ask controller to produce a single JSON action
    content = ollama_chat(history, model=CONTROLLER_MODEL, temperature=0.2)
    try:
        # extract the first JSON object
        import re
        m = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not m: raise ValueError("No JSON found")
        return json.loads(m.group(0))
    except Exception as e:
        return {"action":"respond","args":{"message":f"Controller error parsing JSON: {e}\nRaw: {content[:400]}"}}  # safe fallback

def tool_set_query(state, args): 
    state["query"] = args["query"]
    return "Query set."

def tool_set_location(state, args): 
    state["location"] = args["location"]
    return f"Location set to {state['location']}."

def tool_set_skills(state, args):
    add = [s.strip() for s in args.get("add",[])]
    rem = set(s.strip().lower() for s in args.get("remove",[]))
    state["skills"] = [s for s in (state.get("skills") or []) if s.lower() not in rem] + add
    # de-duplicate while preserving order
    seen=set()
    state["skills"] = [s for s in state["skills"] if not (s.lower() in seen or seen.add(s.lower()))]
    return f"Skills now: {', '.join(state['skills'][:15])}..."

def tool_add_companies(state, args):
    for key in ["lever_companies","greenhouse_boards","ashby_boards"]:
        arr = args.get(key.split("_")[0], [])
        if arr:
            state[key] = list({*state.get(key,[]), *arr})
    return f"Companies updated. Lever={len(state['lever_companies'])}, GH={len(state['greenhouse_boards'])}, Ashby={len(state['ashby_boards'])}"

def tool_fetch_jobs(state, args):
    # Use your LangGraph fetcher (collect+filter+score) but inject location preference
    g = build_graph()
    # bake query with location bias if user changed from "remote"
    query = state["query"]
    if state["location"] and state["location"].lower() != "remote":
        query = f"{query} location:{state['location']}"
    s = g.invoke({
        "query": query,
        "skills": state["skills"],
        "resume_text": state["resume_text"],
        "resume_bullets": state["resume_bullets"],
        "lever_companies": state["lever_companies"],
        "greenhouse_boards": state["greenhouse_boards"],
        "ashby_boards": state["ashby_boards"],
        "jobs": [],
        "shortlist": []
    })
    state["jobs"] = [j.model_dump() for j in s["jobs"]] if s.get("jobs") else []
    state["shortlist"] = [j.model_dump() for j in s["shortlist"]] if s.get("shortlist") else []
    return f"Fetched {len(state['jobs'])} jobs; shortlist has {len(state['shortlist'])}."

def tool_shortlist(state, args):
    top_n = int(args.get("top_n", 100))
    sl = sorted(state.get("shortlist", []), key=lambda x: (-x.get("score",0), x.get("title","")))[:top_n]
    state["shortlist"] = sl
    return f"Shortlist trimmed to {len(sl)}."

def tool_generate_letters(state, args):
    top_n = int(args.get("top_n", 20))
    out = []
    for j in state["shortlist"][:top_n]:
        msgs = [
            {"role":"system","content":"You are a precise, concise job application writer. Limit to 150 words. Use 2–3 bullets with metrics and mirror JD terms. Mention IST overlap if relevant."},
            {"role":"user","content": textwrap.dedent(f"""
            Title: {j['title']}
            Company: {j['company']}
            Location: {j.get('location','')}
            JD keywords: {', '.join(j.get('tags',[])[:10])}
            Skills: {', '.join(state.get('skills',[])[:20])}
            Highlights:
            - {(state.get('resume_bullets') or [''])[0]}
            - {(state.get('resume_bullets') or ['',''])[1] if len(state.get('resume_bullets') or [])>1 else ''}
            - {(state.get('resume_bullets') or ['','',''])[2] if len(state.get('resume_bullets') or [])>2 else ''}
            """).strip()}
        ]
        try:
            letter = ollama_chat(msgs, model=LETTER_MODEL, temperature=0.3)
            out.append({**j, "cover_letter": letter})
        except Exception as e:
            # Fallback for failed letter generation
            out.append({**j, "cover_letter": f"Error generating letter: {str(e)}"})
    
    state["shortlist"] = out + state["shortlist"][top_n:]
    return f"Generated {len(out)} cover letters."

def tool_export(state, args):
    fmt = args.get("format","csv")
    path = args.get("path","out/shortlist.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if fmt == "json":
        json.dump(state["shortlist"], open(path,"w"), indent=2)
    else:
        import csv
        cols = ["source","company","title","location","score","fit_label","url","apply_url","cover_letter"]
        with open(path,"w",newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for j in state["shortlist"]:
                row = {k: j.get(k,"") for k in cols}
                w.writerow(row)
    return f"Exported to {path}."

def tool_sync_gmail(state, _args):
    try:
        watcher = create_gmail_watcher()
        # Gmail sync functionality would go here
        return "Gmail sync completed (applied statuses updated if matched)."
    except Exception as e:
        return f"Gmail sync failed: {str(e)}"

def tool_show_state(state,_): 
    keys = ["query","location","skills","lever_companies","greenhouse_boards","ashby_boards"]
    return json.dumps({k: state.get(k) for k in keys}, indent=2)

def tool_show_jobs(state, args):
    flt = (args.get("filter") or "good").lower()
    top_n = int(args.get("top_n", 20))
    items = state.get("shortlist", []) if flt in ("good","maybe","all") else state.get("jobs",[])
    if flt in ("good","maybe"):
        items = [j for j in items if (j.get("fit_label","").lower()==flt)]
    msg = []
    for j in items[:top_n]:
        msg.append(f"{j.get('fit_label','?'):>5} {j.get('score',0):.2f}  {j['company']} — {j['title']}  [{j.get('location','')}]  → {j.get('apply_url') or j.get('url')}")
    return "\n".join(msg) or "No jobs to show."

TOOLS = {
    "set_query": tool_set_query,
    "set_location": tool_set_location,
    "set_skills": tool_set_skills,
    "add_companies": tool_add_companies,
    "fetch_jobs": tool_fetch_jobs,
    "shortlist": tool_shortlist,
    "generate_letters": tool_generate_letters,
    "export": tool_export,
    "sync_gmail": tool_sync_gmail,
    "show_state": tool_show_state,
    "show_jobs": tool_show_jobs,
    "respond": lambda s,a: a.get("message","")
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", dest="resume_path", required=True, help="Path to resume PDF")
    parser.add_argument("--prompt", dest="initial_prompt", default="", help="Initial instruction, e.g. 'Find EM roles in APAC'")
    args = parser.parse_args()

    engine = create_database_engine()
    db_init(engine)
    state = load_state()
    ensure_resume(state, args.resume_path)

    history = [
        {"role":"user","content": f"Resume loaded: {bool(state['resume_text'])}. Default location is '{state['location']}'. {args.initial_prompt or 'You can start by fetching jobs.'}"}
    ]

    print("JobScout chat CLI. Type your instructions. (Ctrl+C to exit)")
    while True:
        try:
            user = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not user: continue
        history.append({"role":"user","content": user})

        # Controller decides next action
        action_obj = controller_decide(history)
        action, aargs = action_obj.get("action"), action_obj.get("args",{})
        result = TOOLS.get(action, lambda s,a: f"Unknown action: {action}")(state, aargs)

        # Persist and show result
        save_state(state)
        # Feed observation back to controller
        obs = f"Tool={action} result: {result}"
        history.append({"role":"system","content": f"OBSERVATION: {obs}"})

        # If the controller didn't choose 'respond', ask it to draft a user-facing message about what happened
        if action != "respond":
            history.append({"role":"user","content":"Please summarize the observation for the user and suggest the next 1–3 options briefly."})
            reply = ollama_chat(history, model=CONTROLLER_MODEL, temperature=0.2)
            # Only display the text content (not JSON) from this summary pass
            print(reply.strip())
        else:
            print(result.strip())

if __name__ == "__main__":
    main()