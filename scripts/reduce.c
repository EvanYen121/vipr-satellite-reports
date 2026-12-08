/* reduce.c — codon-1-2 frame reduction for VIPR pattern search.
 *
 * Reads fx2tab lines from stdin: "id<TAB>seq[<TAB>...]".  For each sequence,
 * emits 6 lines (both strands x 3 frames):
 *     id<TAB><strand><frame><TAB><reduced>
 * where <reduced> keeps, per codon, positions 1 and 2 (drops position 3), so a
 * guide's YNNG-style pattern (2 literal bases + 1 wildcard, repeating) becomes a
 * contiguous FIXED string with no wildcards -> matchable by grep -F (Aho-Corasick,
 * linear, unaffected by pattern count).  strand: 0=+ (seq), 1=- (revcomp).
 *
 * This is an over-inclusive FILTER; precise coords are recovered later by
 * seqkit locate -d on the surviving candidate sequences.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char comp(char c){
    switch(c){
        case 'A':return 'T'; case 'T':return 'A';
        case 'C':return 'G'; case 'G':return 'C';
        case 'a':return 'T'; case 't':return 'A';
        case 'c':return 'G'; case 'g':return 'C';
        default: return 'N';
    }
}
static char up(char c){ if(c>='a'&&c<='z') return c-32; return c; }

int main(void){
    char *line=NULL; size_t cap=0; ssize_t n;
    char *rc=NULL; size_t rccap=0;
    char *out=NULL; size_t outcap=0;
    while((n=getline(&line,&cap,stdin))!=-1){
        if(n>0 && line[n-1]=='\n'){ line[--n]=0; }
        /* split id \t seq */
        char *tab=memchr(line,'\t',n);
        if(!tab) continue;
        *tab=0;
        char *id=line;
        char *seq=tab+1;
        /* seq may have a trailing \t (empty qual col from fx2tab); cut it */
        char *tab2=strchr(seq,'\t');
        size_t L = tab2 ? (size_t)(tab2-seq) : strlen(seq);
        /* ensure buffers */
        if(rccap < L+1){ rccap=L+1; rc=realloc(rc,rccap); }
        if(outcap < L+1){ outcap=L+1; out=realloc(out,outcap); }
        /* uppercase seq in place */
        for(size_t i=0;i<L;i++) seq[i]=up(seq[i]);
        /* revcomp */
        for(size_t i=0;i<L;i++) rc[L-1-i]=comp(seq[i]);
        rc[L]=0;
        for(int strand=0; strand<2; strand++){
            char *S = strand? rc : seq;
            for(int f=0; f<3; f++){
                size_t o=0;
                for(size_t i=f; i<L; i++){
                    if(((i-f)%3)!=2) out[o++]=S[i];   /* keep codon pos 1,2; drop pos 3 */
                }
                out[o]=0;
                /* id \t <strand><frame> \t reduced */
                fputs(id,stdout);
                fputc('\t',stdout);
                fputc(strand?'-':'+',stdout);
                fputc('0'+f,stdout);
                fputc('\t',stdout);
                fwrite(out,1,o,stdout);
                fputc('\n',stdout);
            }
        }
    }
    free(line); free(rc); free(out);
    return 0;
}
