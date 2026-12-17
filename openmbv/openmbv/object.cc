/*
    OpenMBV - Open Multi Body Viewer.
    Copyright (C) 2009 Markus Friedrich

  This library is free software; you can redistribute it and/or 
  modify it under the terms of the GNU Lesser General Public 
  License as published by the Free Software Foundation; either 
  version 2.1 of the License, or (at your option) any later version. 
   
  This library is distributed in the hope that it will be useful, 
  but WITHOUT ANY WARRANTY; without even the implied warranty of 
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU 
  Lesser General Public License for more details. 
   
  You should have received a copy of the GNU Lesser General Public 
  License along with this library; if not, write to the Free Software 
  Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301 USA
*/

#include "config.h"
#include "object.h"
#include <QMenu>
#include <QApplication>
#include <QGridLayout>
#include <Inventor/nodes/SoDrawStyle.h>
#include <Inventor/actions/SoGetBoundingBoxAction.h>
#include <Inventor/actions/SoSearchAction.h>
#include "mainwindow.h"
#include "compoundrigidbody.h"
#include "utils.h"
#include <boost/algorithm/string/split.hpp>
#include <boost/core/demangle.hpp>

using namespace std;

namespace OpenMBVGUI {

// we use none signaling (quiet) NaN values for double in OpenMBV -> Throw compile error if these do not exist.
static_assert(numeric_limits<double>::has_quiet_NaN, "This platform does not support quiet NaN for double.");

map<SoNode*, Object*> Object::objectMap;

Object::Object(const std::shared_ptr<OpenMBV::Object> &obj, QTreeWidgetItem *parentItem, SoGroup *soParent, int ind) :
  drawThisPath(true), properties(nullptr), clone(nullptr) {

  bool isClone=false;
  if(ind<=-2) { // a ind <=-2 means that this is a cloned object
    isClone=true; // marke this object as a clone
    ind=-ind-3; // fix the index
  }
  object=obj;
  // parent item
  if(ind==-1 || ind>=parentItem->childCount())
    parentItem->addChild(this); // insert as last element
  else
    parentItem->insertChild(ind, this); // insert at position ind
  setFlags(flags() | Qt::ItemIsEditable);

  // craete so basics (Separator)
  soSwitch=new SoSwitch;
  soParent->addChild(soSwitch); // parent so
  soSwitch->ref();
  soSep=new SepNoBBoxForCalls;
  objectMap.emplace(soSep, this);
  soSwitch->addChild(soSep);
  if(obj->getSkipInViewAll()) {
    skipInViewAllIdx = soSep->skipCalls.getNum();
    soSep->skipCalls.setNum(skipInViewAllIdx+1);
    soSep->skipCalls.set1Value(skipInViewAllIdx, 1);
  }

  updateEnable();

  // switch for bounding box
  soBBoxSwitch=new SoSwitch;
  MainWindow::getInstance()->getSceneRootBBox()->addChild(soBBoxSwitch);
  soBBoxSwitch->whichChild.setValue(obj->getBoundingBox()?SO_SWITCH_ALL:SO_SWITCH_NONE);
  soBBoxSep=new SoSeparator;
  soBBoxSwitch->addChild(soBBoxSep);
  soBBoxTrans=new SoMatrixTransform;
  soBBoxSep->addChild(soBBoxTrans);
  soBBoxSep->addChild(MainWindow::getInstance()->bboxColor);
  soBBoxSep->addChild(MainWindow::getInstance()->bboxDrawStyle);
  soBBox=new SoCube;
  soBBoxSep->addChild(soBBox);
  // register callback function on node change
  nodeSensor=new SoNodeSensor(nodeSensorCB, this);
  nodeSensorAttach(drawBoundingBox());

  setText(0, obj->getName().c_str());
  auto &objRef = *obj.get();
  setText(1, boost::core::demangle(typeid(objRef).name()).substr(9).c_str());

  clone=nullptr;
  if(isClone) { // the below code is quite expensive, that's why we do it only if we know that this object is a clone
    map<SoNode*, Object*>::iterator it;
    for(it=objectMap.begin(); it!=objectMap.end(); it++)
      if(this!=it->second && it->second->object->getFullName()==object->getFullName())
        break;
    clone = it==objectMap.end()?NULL:it->second;
  }

  if(clone && clone->properties) {
    properties=clone->properties;
    properties->setParentObject(this);
    boundingBoxEditor=clone->boundingBoxEditor;
  }
}

void Object::nodeSensorAttach(bool attach) {
  if(!attach) {
    nodeSensor->detach();
    return;
  }

  QTreeWidgetItem *parentItem = QTreeWidgetItem::parent();
  auto *crb=dynamic_cast<CompoundRigidBody*>(parentItem);
  if(!crb)
    nodeSensor->attach(soSep);
  else // for a Object in a CompoundRigidBody also the CompoundRigidBody must be honored on node changes
    nodeSensor->attach(crb->soSep);
}

Object::~Object() {
  if(sceneRootToSoSepPath) sceneRootToSoSepPath->unref();
  // delete scene graph
  SoSearchAction sa;
  sa.setInterest(SoSearchAction::FIRST);
  sa.setNode(soSwitch);
  sa.apply(MainWindow::getInstance()->getSceneRoot());
  SoPath *p=sa.getPath();
  if(p) ((SoSwitch*)p->getNodeFromTail(1))->removeChild(soSwitch);
  // delete bbox scene graph
  sa.setNode(soBBoxSwitch);
  sa.apply(MainWindow::getInstance()->getSceneRootBBox());
  p=sa.getPath();
  if(p) ((SoSwitch*)p->getNodeFromTail(1))->removeChild(soBBoxSwitch);
  // delete the rest
  delete nodeSensor;
  soSwitch->unref();
  if(!isCloneToBeDeleted)
    delete properties;
  for(auto [node,obj] : objectMap)
    if(obj==this) {
      objectMap.erase(node);
      break;
    }
}

PropertyDialog *Object::getProperties() {
  if(!properties)
    createProperties();
  return properties;
}

void Object::createProperties() {
  properties=new PropertyDialog(this);

  //GUI editors
  auto *deleteObject=new QAction(Utils::QIconCached("deleteobject.svg"), "Delete Object", properties);
  deleteObject->setObjectName("Group::deleteObject");
  connect(deleteObject,&QAction::triggered,this,[this](){
    static_cast<Object*>(properties->getParentObject())->deleteObjectSlot();
  });
  properties->addContextAction(deleteObject);

  if(!clone) {
    auto *enableEditor=new BoolEditor(properties, Utils::QIconCached("drawobject.svg"), "Draw object", "Object::draw", false);
    enableEditor->setOpenMBVParameter(object, &OpenMBV::Object::getEnable, &OpenMBV::Object::setEnable);
    properties->addPropertyAction(enableEditor->getAction()); // add this editor also to the context menu for convinience
    connect(enableEditor, &BoolEditor::stateChanged, this, [this](bool b){
      updateEnable();
    });

    boundingBoxEditor=new BoolEditor(properties, Utils::QIconCached("bbox.svg"), "Show bounding box", "Object::boundingBox", false);
    boundingBoxEditor->setOpenMBVParameter(object, &OpenMBV::Object::getBoundingBox, &OpenMBV::Object::setBoundingBox);
    properties->addPropertyAction(boundingBoxEditor->getAction()); // add this editor also to the context menu for convinience
    connect(boundingBoxEditor, &BoolEditor::stateChanged, this, [this](bool b){
      nodeSensorAttach(b);
      static_cast<Object*>(properties->getParentObject())->setBoundingBox(b);
    });

    auto *skipInViewAllEditor=new BoolEditor(properties, QIcon(), "Skip in view-all", "Object::skipInViewAll", false);
    skipInViewAllEditor->setOpenMBVParameter(object, &OpenMBV::Object::getSkipInViewAll, &OpenMBV::Object::setSkipInViewAll);
    connect(skipInViewAllEditor, &BoolEditor::stateChanged, this, [this](bool b){
      if(skipInViewAllIdx==-1) {
        skipInViewAllIdx = soSep->skipCalls.getNum();
        soSep->skipCalls.setNum(skipInViewAllIdx+1);
      }
      soSep->skipCalls.set1Value(skipInViewAllIdx, b ? 1 : -1); // use -1 instead of removing this index from the list of int // 1 is the viewAll call
    });
  }
}

QString Object::getInfo() {
  return QString("<b>Path:</b> %1<br/>").arg(object->getFullName().c_str())+
         QString(R"(<b>Class:</b> <img src="%1" width="16" height="16"/> %2)").
           arg((Utils::getIconPath()+"/"+getIconFile()).c_str()).
           arg(QString(metaObject()->className()).replace("OpenMBVGUI::", ""));  // remove the namespace
}

void Object::nodeSensorCB(void *data, SoSensor*) {
  auto *object=(Object*)data;
  if(object->drawBoundingBox()) {
    if(!object->sceneRootToSoSepPath) {
      SoSearchAction sa;
      sa.setInterest(SoSearchAction::FIRST);
      sa.setNode(object->soSep);
      sa.setSearchingAll(true);
      sa.apply(MainWindow::getInstance()->getSceneRoot());
      object->sceneRootToSoSepPath=sa.getPath();
      object->sceneRootToSoSepPath->ref();
    }
    static auto *bboxAction=new SoGetBoundingBoxAction(SbViewportRegion(0,0));
    bboxAction->apply(object->sceneRootToSoSepPath);
    auto bbox=bboxAction->getXfBoundingBox();
    float x,y,z;
    bbox.getSize(x,y,z);
    object->soBBox->width.setValue(x*1.05);
    object->soBBox->height.setValue(y*1.05);
    object->soBBox->depth.setValue(z*1.05);
    const SbMatrix &m=bbox.getTransform();
    SbVec3f t, s;
    SbRotation r, so;
    m.getTransform(t,r,s,so);
    SbMatrix m2;
    m2.setTransform(bbox.getCenter(),r,s,so);
    object->soBBoxTrans->matrix.setValue(m2);
  }
}

void Object::deleteObjectSlot() {
  // deleting an QTreeWidgetItem will remove the item from the tree (this is safe at any time)
  delete this;
  
  MainWindow::getInstance()->updateBackgroundNeeded();

  MainWindow::getInstance()->updateRealTimeUsed();
}

void Object::replaceBBoxHighlight() {
  nodeSensorAttach(drawBoundingBox());
  soBBoxSwitch->whichChild.setValue(drawBoundingBox()?SO_SWITCH_ALL:SO_SWITCH_NONE);
  if(highlight) {
    int idx = soBBoxSep->findChild(MainWindow::getInstance()->bboxColor);
    if(idx>=0) soBBoxSep->replaceChild(idx, MainWindow::getInstance()->highlightColor);
    idx = soBBoxSep->findChild(MainWindow::getInstance()->bboxDrawStyle);
    if(idx>=0) soBBoxSep->replaceChild(idx, MainWindow::getInstance()->highlightDrawStyle);
  }
  else {
    int idx = soBBoxSep->findChild(MainWindow::getInstance()->highlightColor);
    if(idx>=0) soBBoxSep->replaceChild(idx, MainWindow::getInstance()->bboxColor);
    idx = soBBoxSep->findChild(MainWindow::getInstance()->highlightDrawStyle);
    if(idx>=0) soBBoxSep->replaceChild(idx, MainWindow::getInstance()->bboxDrawStyle);
  }
}

void Object::setBoundingBox(bool value) {
  nodeSensorAttach(value);
  if(properties) {
    boundingBoxEditor->blockSignals(true);
    boundingBoxEditor->getAction()->setChecked(value);
    boundingBoxEditor->blockSignals(false);
  }
  else
    object->setBoundingBox(value);
  replaceBBoxHighlight();
  // update boundingbox action if true
  if(value)
    nodeSensorCB(this, nullptr);
}

void Object::setHighlight(bool value) {
  highlight=value;
  replaceBBoxHighlight();
  // update boundingbox action if true
  if(value)
    nodeSensorCB(this, nullptr);
}

void Object::updateEnable() {
  // enable or disable
  QPalette palette;
  QTreeWidgetItem *parentItem = QTreeWidgetItem::parent();
  if((dynamic_cast<Object*>(parentItem)==nullptr && object->getEnable()) || (object->getEnable() && ((Object*)parentItem)->drawThisPath)) {
    drawThisPath=true;
    setData(0, Qt::UserRole, true); // UserRole is used by AbstractViewFilter for normal/grayed items
    setData(0, Qt::ForegroundRole, palette.brush(QPalette::Active, QPalette::Text));
  }
  else {
    drawThisPath=false;
    setData(0, Qt::UserRole, false); // UserRole is used by AbstractViewFilter for normal/grayed items
    setData(0, Qt::ForegroundRole, palette.brush(QPalette::Disabled, QPalette::Text));
  }
  function<void(QTreeWidgetItem *item, bool enable)> walk;
  walk = [&walk](QTreeWidgetItem *item, bool enable) {
    for(int i=0; i<item->childCount(); ++i) {
      auto c = static_cast<Object*>(item->child(i));
      c->drawThisPath = enable; // set drawThisPath of this element
      c->soSwitch->whichChild.setValue(c->drawThisPath?SO_SWITCH_ALL:SO_SWITCH_NONE); // set also the switch of this element (some elements (e.g. IvScreenAnnotation) do not honor its parent soSwitch state)
      QPalette palette;
      c->setData(0, Qt::UserRole, enable); // UserRole is used by AbstractViewFilter for normal/grayed items
      c->setData(0, Qt::ForegroundRole, palette.brush(enable ? QPalette::Active : QPalette::Disabled, QPalette::Text));
      walk(c, enable);
    }
  };
  walk(this, drawThisPath);

  soSwitch->whichChild.setValue(drawThisPath?SO_SWITCH_ALL:SO_SWITCH_NONE); // set the switch state of this element
}

Object* Object::getObjectByPath(const std::string &path, Object *relTo) {
  if(path[0]!='/' && path.substr(0,3)!="../") {
    msgStatic(Error)<<"Illegal path '"<<path<<"': must start with '/' or '../'."<<endl;
    return nullptr;
  }

  // split path
  vector<string> pathVec;
  boost::split(pathVec, path, boost::is_any_of("/"));

  size_t iStart = 0;
  Object* obj = nullptr;
  if(path[0]=='/' && path[1]=='/') {
    // search root
    obj = relTo;
    while(obj->QTreeWidgetItem::parent())
      obj = static_cast<Object*>(obj->QTreeWidgetItem::parent());
    iStart = 2;
  }
  else if(path[0]=='.' && path[1]=='.' && path[2]=='/') {
    // search base
    obj = relTo;
    for(iStart=0; iStart<pathVec.size(); ++iStart)
      if(pathVec[iStart]=="..")
        obj = static_cast<Object*>(obj->QTreeWidgetItem::parent());
      else
        break;
  }
  else {
    msgStatic(Error)<<"Illegal path '"<<path<<"': must start with '../' or '//'."<<endl;
    return nullptr;
  }

  // search path

  for(size_t i=iStart; i<pathVec.size(); ++i) {
    bool found=false;
    for(int c=0; c<obj->childCount(); ++c) {
      if(obj->child(c)->text(0).toStdString()==pathVec[i]) {
        obj = static_cast<Object*>(obj->child(c));
        found=true;
        break;
      }
    }
    if(!found) {
      msgStatic(Error)<<"Illegal path '"<<path<<"': not found."<<endl;
      return nullptr;
    }
  }

  return obj;
}

string Object::getAbsPath() const {
  string path;
  auto obj = this;
  while(obj->QTreeWidgetItem::parent()) {
    path = obj->text(0).toStdString() + "/" + path;
    obj = static_cast<Object*>(obj->QTreeWidgetItem::parent());
  }
  return "//"+path.substr(0, path.size()-1);
}

}
