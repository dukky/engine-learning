import chess.pgn,random,sys
random.seed(1225)
f=open(sys.argv[1]);out=open(sys.argv[2],'w');n=0
while True:
    g=chess.pgn.read_game(f)
    if g is None: break
    us=chess.WHITE if g.headers['White'].lower().startswith('rustduck') else chess.BLACK
    if not g.headers['White' if us else 'Black'].lower().startswith('rustduck'): continue
    if g.headers.get('FEN'): continue
    b=g.board();ok=[];mv=[]
    for node in g.mainline():
        if b.turn==us and 'book' not in ' '.join(node.comments) and b.legal_moves.count()>2:
            npm=sum(len(b.pieces(t,c))*v for t,v in((2,3),(3,3),(4,5),(5,9)) for c in(True,False))
            c=' '.join(node.comments).split('/')[0].strip()
            try: s=float(c)
            except ValueError: s=99
            if abs(s)<=1.5 and npm>=12: ok.append((len(mv),npm))
        mv.append(node.move.uci());b.push(node.move)
    # one position a game: half of the games give a full-board one if they have any
    full=[x for x in ok if x[1]>=46]
    if full and random.random()<.5: ok=full
    elif [x for x in ok if x[1]<46]: ok=[x for x in ok if x[1]<46]
    if not ok: continue
    k,npm=random.choice(ok)
    out.write(f"{n} {npm} {' '.join(mv[:k])}\n");n+=1
print(n)
