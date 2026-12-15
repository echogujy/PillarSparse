// Generic mcSPARSE API, CSR int32 indices. Caller retains all GPU buffers.
#include <mcsparse/mcsparse.h>
#include <cstdio>
#include <memory>
#include <new>

struct Plan {
    mcsparseHandle_t h{};
    mcsparseSpMatDescr_t csr{};
    mcsparseDnMatDescr_t x{}, y{};
    bool sampled{};
    mcsparseSpMMAlg_t alg{};
    mcsparseOperation_t opB{};
    float one=1.f, zero=0.f;
    void *workspace{};
    size_t bytes=0;
    ~Plan(){
        if(workspace) mcFree(workspace);
        if(y) mcsparseDestroyDnMat(y);
        if(x) mcsparseDestroyDnMat(x);
        if(csr) mcsparseDestroySpMat(csr);
        if(h) mcsparseDestroy(h);
    }
    mcsparseStatus_t invoke(int phase){
        constexpr auto N=MCSPARSE_OPERATION_NON_TRANSPOSE;
        constexpr auto S=MCSPARSE_SDDMM_ALG_DEFAULT;
        constexpr auto F=MACA_R_32F;
        if(sampled){
            if(phase==0) return mcsparseSDDMM_bufferSize(h,N,opB,&one,x,y,&zero,csr,F,S,&bytes);
            if(phase==1) return mcsparseSDDMM_preprocess(h,N,opB,&one,x,y,&zero,csr,F,S,workspace);
            return mcsparseSDDMM(h,N,opB,&one,x,y,&zero,csr,F,S,workspace);
        }
        if(phase==0) return mcsparseSpMM_bufferSize(h,N,opB,&one,csr,x,&zero,y,F,alg,&bytes);
        if(phase==1) return mcsparseSpMM_preprocess(h,N,opB,&one,csr,x,&zero,y,F,alg,workspace);
        return mcsparseSpMM(h,N,opB,&one,csr,x,&zero,y,F,alg,workspace);
    }
};
static thread_local char error[256];
static int check(const char *where, mcsparseStatus_t rc){
    if(!rc) return 0;
    auto name=mcsparseGetErrorName(rc);
    snprintf(error,sizeof(error),"%s: %d %s",where,int(rc),name?name:"unknown");
    return int(rc);
}
#define TRY(name,call) do {if(check(name,call)) return nullptr;} while(0)
extern "C" const char *mc_problem(){return error;}
// SpMM layout 0: row major, 1: column major, 2: transposed row-major B.
// SDDMM layout 0: row-major NT, 1: row/col NN, 2: row/row NN, 3: col/col NT.
extern "C" Plan *plan_new(int sampled,int m,int n,int k,int nnz,int bf,int bfout,int layout,int alg,
        void *rp,void *ci,void *values,void *lhs,void *rhs,void *stream){
    std::unique_ptr<Plan> p(new Plan());
    p->sampled=sampled;
    p->alg=static_cast<mcsparseSpMMAlg_t>(alg);
    p->opB=((sampled && (layout==0 || layout==3))||(!sampled && layout==2))?
           MCSPARSE_OPERATION_TRANSPOSE:MCSPARSE_OPERATION_NON_TRANSPOSE;
    auto in=bf?MACA_R_16BF:MACA_R_32F;
    auto out=bfout?MACA_R_16BF:MACA_R_32F;
    constexpr auto R=MCSPARSE_ORDER_ROW, C=MCSPARSE_ORDER_COL;
    TRY("create",mcsparseCreate(&p->h));
    TRY("stream",mcsparseSetStream(p->h,static_cast<mcStream_t>(stream)));
    TRY("csr",mcsparseCreateCsr(&p->csr,m,n,nnz,rp,ci,values,MCSPARSE_INDEX_32I,MCSPARSE_INDEX_32I,
                              MCSPARSE_INDEX_BASE_ZERO,sampled?out:in));
    if(sampled){
        TRY("X",mcsparseCreateDnMat(&p->x,m,k,layout==3?m:k,lhs,in,layout==3?C:R));
        if(layout==3){TRY("Y",mcsparseCreateDnMat(&p->y,n,k,n,rhs,in,C));}
        else if(layout==0){TRY("Y",mcsparseCreateDnMat(&p->y,n,k,k,rhs,in,R));}
        else {TRY("Y",mcsparseCreateDnMat(&p->y,k,n,layout==1?k:n,rhs,in,layout==1?C:R));}
    }else{
        if(layout==2){TRY("B",mcsparseCreateDnMat(&p->x,k,n,n,lhs,in,R));}
        else {TRY("B",mcsparseCreateDnMat(&p->x,n,k,layout==1?n:k,lhs,in,layout==1?C:R));}
        TRY("out",mcsparseCreateDnMat(&p->y,m,k,layout==1?m:k,rhs,out,layout==1?C:R));
    }
    TRY("bufferSize",p->invoke(0));
    if(p->bytes){
        auto e=mcMalloc(&p->workspace,p->bytes);
        if(e!=mcSuccess){
            snprintf(error,sizeof(error),"workspace %zu bytes: %s",p->bytes,mcGetErrorString(e));
            return nullptr;
        }
    }
    return p.release();
}
extern "C" int plan_prep(Plan *p){return check("preprocess",p->invoke(1));}
extern "C" int plan_run(Plan *p){return check(p->sampled?"SDDMM":"SpMM",p->invoke(2));}
extern "C" size_t plan_size(Plan *p){return p->bytes;}
extern "C" void plan_free(Plan *p){delete p;}
