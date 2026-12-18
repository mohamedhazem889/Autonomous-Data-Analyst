import io,json,sqlite3,uuid,re,logging
from pathlib import Path
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException, Header
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from backend.analysis import graph, profile, records

app=FastAPI(title="Autonomous Data Analyst")
STORE=Path("storage"); STORE.mkdir(exist_ok=True)
DB=STORE/"history.db"
def connect():
    con=sqlite3.connect(DB)
    con.execute("CREATE TABLE IF NOT EXISTS messages (session TEXT, dataset TEXT, question TEXT, answer TEXT)")
    return con
def session_dir(token):
    if not re.fullmatch(r"[a-f0-9]{64}",token or ""): raise HTTPException(400,"Invalid session")
    p=STORE/token; p.mkdir(exist_ok=True); return p
def dataset_path(token,dataset):
    if not re.fullmatch(r"[a-f0-9]{32}",dataset): raise HTTPException(400,"Invalid dataset")
    p=session_dir(token)/(dataset+".pkl")
    if not p.exists(): raise HTTPException(404,"Dataset not found")
    return p

@app.get("/api/health")
def health(): return {"status":"ok"}

@app.post("/api/upload")
async def upload(file:UploadFile=File(...),x_session:str=Header(...)):
    folder=session_dir(x_session)
    raw=await file.read(20*1024*1024+1)
    if len(raw)>20*1024*1024: raise HTTPException(413,"Maximum 20 MB")
    try:
        suffix=Path(file.filename or "").suffix.lower()
        if suffix==".csv": df=pd.read_csv(io.BytesIO(raw))
        elif suffix==".xlsx": df=pd.read_excel(io.BytesIO(raw))
        else: raise ValueError("Use CSV or XLSX")
        if df.empty or len(df)>200000 or len(df.columns)>100: raise ValueError("Dataset must have 1–200000 rows and at most 100 columns")
        df.columns=df.columns.map(str)
        if not df.columns.is_unique: raise ValueError("Duplicate column names")
    except Exception as e: raise HTTPException(400,str(e))
    dataset=uuid.uuid4().hex
    df.to_pickle(folder/(dataset+".pkl"))
    return {"dataset":dataset,"filename":file.filename,"profile":profile(df),"preview":records(df.head(10))}

class Request(BaseModel):
    dataset:str
    question:str=Field(min_length=1,max_length=4000)

@app.get("/api/history/{dataset}")
def history(dataset:str,x_session:str=Header(...)):
    dataset_path(x_session,dataset)
    with connect() as con:
        rows=con.execute("SELECT question,answer FROM messages WHERE session=? AND dataset=? ORDER BY rowid",(x_session,dataset)).fetchall()
    return [{"question":q,"answer":json.loads(a)} for q,a in rows]

@app.post("/api/analyze")
def analyze(req:Request,x_session:str=Header(...)):
    df=pd.read_pickle(dataset_path(x_session,req.dataset))
    previous=history(req.dataset,x_session)[-5:]
    def events():
        state={"df":df,"question":req.question,"history":[{"question":r["question"],"answer":r["answer"]["answer"]} for r in previous],"attempts":0}
        def event(obj): return json.dumps(obj,ensure_ascii=False,default=str)+"\n"
        try:
            for update in graph.stream(state,stream_mode="updates"):
                for node,values in update.items():
                    state.update(values)
                    yield event({"type":"progress","node":node,"attempt":state.get("attempts",0)})
            review=state["review"]
            result={"answer":review["answer"],"approved":review["approved"],"feedback":review["feedback"],"charts":state.get("charts",[]),"results":state.get("results",[])}
            with connect() as con:
                con.execute("INSERT INTO messages VALUES (?,?,?,?)",(x_session,req.dataset,req.question,json.dumps(result,ensure_ascii=False)))
            yield event({"type":"result","data":result})
        except Exception:
            logging.exception("Analysis failed")
            yield event({"type":"error","message":"Analysis failed. Check backend logs and Groq configuration."})
    return StreamingResponse(events(),media_type="application/x-ndjson")
