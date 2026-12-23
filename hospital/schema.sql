create table if not exists users(
 id serial primary key,name text not null,email text unique not null,role text not null check(role in ('admin','doctor')),
 password text not null,active boolean not null default true
);
create table if not exists sessions(
 token text primary key,uid integer not null references users,expires timestamptz not null
);
create table if not exists settings(id int primary key,model text,fold int,viewpatients boolean);
alter table settings add column if not exists screen_fold int not null default 0 check(screen_fold between 0 and 4);
insert into settings(id,model,fold,viewpatients) values(1,'attn_mil',0,false) on conflict do nothing;
create table if not exists patients(id serial primary key,name text not null,year integer,sex text,note text);
create table if not exists studies(
 id serial primary key,patient int references patients,author int references users,created timestamptz default now(),
 updated timestamptz default now(),sample integer,net int default 0,total int not null default 1,
 result jsonb,note text default '',stage int default 0,version integer default 0,snapshot jsonb
);
create table if not exists images(study int references studies,idx int,content bytea not null,primary key(study,idx));
create table if not exists events(id serial primary key,actor text,action text,target text,created timestamptz default now());
create index if not exists by_patient on studies(patient);
