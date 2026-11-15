"""Technical overlapping windows with explicit prediction ownership; no semantic size target."""


def windows(length,maximum,overlap):
    if length<0 or maximum<2 or not 0<overlap<maximum:raise ValueError('Invalid window policy')
    starts=list(range(0,max(1,length-overlap),maximum-overlap)) if length else []
    result=[]
    for start in starts:
        end=min(length,start+maximum)
        if result and result[-1]['end']==length:break
        result.append({'start':start,'end':end})
    for index,current in enumerate(result):
        current['owner_start']=0 if index==0 else (current['start']+result[index-1]['end'])//2
        current['owner_end']=length if index==len(result)-1 else (current['end']+result[index+1]['start'])//2
    return result


def piece_windows(piece_counts,maximum_words=96,overlap=24,maximum_pieces=510):
    if any(type(n) is not int or n<0 or n>maximum_pieces for n in piece_counts):raise ValueError('Unsupported single-word piece count')
    if maximum_words<2 or not 0<overlap<maximum_words:raise ValueError('Invalid word window policy')
    result=[];start=0
    while start<len(piece_counts):
        end=start;total=0
        while end<len(piece_counts) and end-start<maximum_words and total+piece_counts[end]<=maximum_pieces:
            total+=piece_counts[end];end+=1
        if end==start:raise ValueError('No progress in bounded word window')
        result.append({'start':start,'end':end,'pieces':total})
        if end==len(piece_counts):break
        start=max(start+1,end-min(overlap,max(0,(end-start)//2)))
    for index,current in enumerate(result):
        current['owner_start']=0 if index==0 else (current['start']+result[index-1]['end'])//2
        current['owner_end']=len(piece_counts) if index==len(result)-1 else (current['end']+result[index+1]['start'])//2
    return result


def source_segments(text,boundaries):
    # Retain trailing whitespace with the last content segment, never as a new empty opinion.
    cuts=sorted({int(b['offset']) for b in boundaries if 0<int(b['offset'])<len(text) and text[int(b['offset']):].strip()}|{len(text)})
    result=[];start=0
    for end in cuts:
        if end<=start:continue
        result.append({'start':start,'end':end,'text':text[start:end]});start=end
    if ''.join(row['text'] for row in result)!=text:raise ValueError('Source coverage failure')
    return result
